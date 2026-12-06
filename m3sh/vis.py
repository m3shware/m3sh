# Copyright 2024-2026, m3shware developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

""" Visualization using VTK.

Wrapper functions for `VTK <https://vtk.org/doc/nightly/html>`_ functionality,
see e.g. [1]_ for an introduction. This is not meant as a full featured set of
visualization routines but should serve as a quick and convenient way to
achieve basic visualization tasks.

Example
-------
This module can be used as a stand-alone OBJ file viewer:

>>> python vis.py file.obj --edges --aabb

opens a graphics window and displays the contents of `file.obj`. Omitting all
arguments except the input file results in basic mesh rendering.

All plotting functions expect 3-d point coordinates. For 2-d points stored as
rows of a matrix, a third coordinate can be added via:

>>> points = np.insert(points, 2, 0.0, axis=-1)

References
----------
.. [1] VTK Book
"""

import sys
import os

os.environ["QT_QPA_PLATFORM"] = "xcb"

from pathlib import Path
from argparse import ArgumentParser

import numpy as np
import vtk

from vtk.util import colors
from vtk.util.numpy_support import numpy_to_vtk
from vtk.util.numpy_support import vtk_to_numpy

from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

try:
    from PySide6 import QtWidgets
except ImportError:
    print('no Qt support found')


# Main render window. Always created show(). Windows created by window()
# are considered secondary windows. They are closed once the main window
# is closed.
_renwin = None

# The current render of the main window. This is either the last renderer
# created or set as current via canvas().
_renderer = None

# Overlay viewport of the main window. Renderer on layer 1, transparent
# background by default. All other renderers at on layer 0 and opaque.
# This render is created and removed on demand (default key 'h' for help).
_splash = None
_help_message = None

# All renderers of the main window. Does not include renderers of secondary
# windows which are currently limited to a single renderer on layer 0.
_renderers = []

# All render window interactors including the interactors of secondary
# windows.
_interactors = []

# ANSI escape sequences to start and end bold terminal output. Not all
# terminals may support this.
BOLD = '\33[1m'
ENDC = '\33[0m'


def add(obj, renderer=None):
    """ Display object.

    Queue `obj` for display. The `renderer` argument should be a value
    returned by :func:`canvas`. The rendering loop starts after calling
    :func:`show`.

    Parameters
    ----------
    obj : Prop or vtkActor
        Instance of a render object.
    renderer : vtkRenderer or vtkRenderWindow, optional
        The viewport to display the object. If :obj:`None`, the current
        viewport is used or a new one is created if this is the first
        object to be displayed.

    Returns
    -------
    vtkRenderer
        The renderer instance used for display. Equal to `renderer` if
        not :obj:`None` on input.

    Notes
    -----
    It is almost never necessary to use this function directly. It is
    used by all drawing and plotting commands automatically.
    """
    if renderer is not None:
        if isinstance(renderer, vtk.vtkRenderWindow):
            # It is assumed that this window was created by window().
            # The actor get placed on its unique renderer.
            renderer = renderer.GetRenderers().GetFirstRenderer()

        assert isinstance(renderer, vtk.vtkRenderer)
    else:
        # No renderer is given. Either create a new one or use the current
        # renderer if there is one.
        if _renderer is None:
            # Create initial renderer. Sets the global _renderer variable
            # and caches the renderer to be processed by show() later.
            canvas()

        # The global _renderer variable has been updated by canvas() and
        # no longer holds a None value.
        renderer = _renderer

    # Get the wrapped vtkProp instance. This is the most general object
    # type that can be added to the scene.
    prop = obj.prop if isinstance(obj, Prop) else obj
    renderer.AddViewProp(prop)

    return renderer


def canvas(*args, color=None, top_color=None, camera=None, transparent=None,
           interactive=None, layer=None, shadows=None, hidden_line=None,
           FXAA=None):
    """ Create or modify viewport.

    Change properties of an existing renderer or create a new one inside the
    main render window.

    The variable length argument list `args` may hold 0 (to create a new
    viewport with default settings that spans the whole render window), 1
    (to make `renderer` the current viewport), 4 (to set viewport dimensions
    of the current renderer) or 5 values as documented below.

    Parameters
    ----------
    renderer : vtkRenderer, optional
        Viewport identifier. Specify to change properties of a previously
        created viewport or make `renderer` the current viewport.
    xmin, xmax : float, optional
        The x-coordinate range of the viewport in the interval [0, 1].
    ymin, ymax : float, optional
        The y-coordinate range of the viewport in the interval [0, 1].
    color : array_like, shape (3,), optional
        Background color, defaults to a white background.
    top_color : array_like, shape (3, ), optional
        Top color for gradient backgrounds. Disabled by default.
    camera : vtkRenderer or vtkCamera, optional
        Shared camera. By default each renderer has its own camera.
    transparent : bool, optional
        Toggle transparent background. Renderers are opaque by default.
    interactive : bool, optional
        Toggle event notification. Setting `interactive` to :obj:`False`
        will prevent a viewport from receiving events. Widgets placed in
        such a non-interactive renderer still receive interaction events.
    layer : int, optional
        Layer index. Only for internal use.
    shadows : bool, optional
        Render shadows, experimental. Shadows are not computed correctly
        in non-square viewports! Disabled by default.
    hidden_line : bool, optional
        Hidden line removal in wireframe mode. Disabled by default.
    FXAA : bool, optional
        Toggle anti-aliasing. Disabled by default.

    Returns
    -------
    vtkRenderer
        Active viewport. All subsequent plotting happens in this viewport.

    Notes
    -----
    All keyword arguments that hold :obj:`None` do not modify properties of
    a viewport.
    """
    # The active renderer is a global state variable that is modified
    # inside this function.
    global _renderer

    if len(args) == 1 or len(args) == 5:
        # A renderer is given. Change its properties if they are given.
        # The passed renderer also becomes the active renderer.
        _renderer = args[0]

        # Remove the viewport argument from the argument list for easy
        # access of the vieport dimension parameters.
        args = args[1:]
    elif len(args) == 0 or len(args) == 4:
        # No renderer is given. Create a new one and set its properties
        # to the given values or global defaults. The renderer becomes
        # the active renderer.
        _renderer = vtk.vtkRenderer()
        _renderer.SetUseDepthPeeling(1)
        _renderer.SetOcclusionRatio(0.1)
        _renderer.SetMaximumNumberOfPeels(50)

        lightkit = vtk.vtkLightKit()
        lightkit.AddLightsToRenderer(_renderer)

        # Add the new renderer to the list of all renderers of the main
        # render window. Otherwise the generated list is consumed when
        # the main window instance is created in show().
        if _renwin is not None:
            _renwin.AddRenderer(_renderer)
        else:
            _renderers.append(_renderer)

        # Default camera orientation. Overwritten later if the camera
        # argument is given.
        cam = _renderer.GetActiveCamera()
        cam.SetPosition(1.0, -0.3, 0.25)
        cam.SetViewUp(0.0, 0.0, 1.0)

        # Assign default color for new renderers if no color is given.
        if color is None:
            _renderer.SetBackground(colors.white)
    else:
        raise ValueError('wrong number of positional arguments')

    if len(args) == 4:
        _renderer.SetViewport(args[0], args[2],         # lower left
                              args[1], args[3])         # upper right

    if camera is not None:
        # Set the provided camera. Either directly or use the camera of
        # another renderer. The latter case will sync the viewports.
        if isinstance(camera, vtk.vtkRenderer):
            camera = camera.GetActiveCamera()

        _renderer.SetActiveCamera(camera)

    if color is not None:
        _renderer.SetBackground(color)

    if transparent is not None:
        _renderer.SetPreserveColorBuffer(transparent)

    if interactive is not None:
        _renderer.SetInteractive(interactive)

    if shadows is not None:
        # Note that shadows are wrong when rendering to non-square
        # windows (known bug).
        _renderer.SetUseShadows(shadows)

    if FXAA is not None:
        _renderer.SetUseFXAA(FXAA)

    if hidden_line is not None:
        _renderer.SetUseHiddenLineRemoval(hidden_line)

    # Viewports can be layered, i.e., occupy the same region in a render
    # window or overlap partially. In this case it can be useful to set
    # all viewports except for the bottom one as transparent (this is
    # VTK's default behavior when using the `layer` argument).
    if layer is not None:
        # The render window to which this renderer belongs needs to
        # support multiple layers for this to work, see show() and the
        # method SetNumberOfLayers() of a render window.
        _renderer.SetLayer(layer)

    # A None value will not touch values for the top background color
    # and gradient background setting. A False value disables gradient
    # background for this renderer.
    if top_color is False:
        _renderer.SetGradientBackground(False)
    elif top_color is not None:
        _renderer.SetBackground2(top_color)
        _renderer.SetGradientBackground(True)

    return _renderer


def delete(*actors, renderer=None):
    """ Remove actor(s).

    Search all defined viewports and remove the given actor(s).

    Parameters
    ----------
    *actors
        Arbitrary number of actors derived from :class:`Prop` or instances
        of vtkActor to be removed.
    renderer : vtkRenderer, optional
        If not :obj:`None`, actors are only removed from this renderer.

    Notes
    -----
    This will prevent an object from being displayed. As long as there are
    other references to it, it will not be removed from memory.
    """
    if renderer is None:
        for iren in _interactors:
            window = iren.GetRenderWindow()
            renderers = window.GetRenderers()

            for renderer in renderers:
                for actor in actors:
                    if isinstance(actor, Prop):
                        actor = actor.prop

                    renderer.RemoveViewProp(actor)
    else:
        for actor in actors:
            if isinstance(actor, Prop):
                actor = actor.prop

            renderer.RemoveViewProp(actor)


def pick(x, y, items, *, iren=None):
    """ Perform pick action.

    Performs a pick operation at given display coordinates. Cell, point, and
    prop picking is supported.

    Parameters
    ----------
    x, y : int
        Pick position in display coordinates.
    items : {'verts', 'cells', 'props'}
        Defines the pick style. Pick points, cells, or props.
    iren : vtkRenderWindowInteractor, optional
        Affected render window interactor.

    Returns
    -------
    actor : vtkActor
        Results in :obj:`None` if nothing was picked. To find the
        corresponding :class:`Prop` instance (if any) match this value
        against the :attr:`Prop.prop` instance attribute.
    point : ndarray, shape (3,)
        World coordinates of the picked point. Always returned but invalid
        if nothing was picked.
    point_id : int
        Point identifier, :obj:`None` if no point was picked. Only returned
        during point picking and cell picking.
    cell_id : int
        Cell identifier, :obj:`None` if no cell was picked. Only returned
        during cell picking.

    Notes
    -----
    By default all render objects created by functions in this module are
    not pickable. To make an object available for picking, modify its
    :attr:`~Prop.pickable` attribute.

    A successful pick operation returns the picked actor and information
    about the picked cell or point, respectively. When picking cells the
    coordinates of the intersection of the pick ray and the picked cell is
    returned in `point`. In addition to the index `cell_id` of the picked,
    the index of the closest vertex of the picked cells to this location is
    returned as `point_id`.
    """
    # Get the viewport that corresponds to the given location. What happens
    # if window coordinates are out of bounds?
    if iren is None:
        iren = _renwin.GetInteractor()

    renderer = iren.FindPokedRenderer(x, y)

    # The pick was successful, i.e., an actor was intersected with the pick
    # ray if the actor returned by the picker is not None.
    if items == 'props':
        picker = vtk.vtkPropPicker()
        picker.Pick(x, y, 0, renderer)

        return picker.GetProp3D(), np.array(picker.GetPickPosition())
    elif items == 'verts':
        # A point picker ignores occlusion of points by faces of a mesh. Use
        # a cell picker instead. Use a point picker only for point clouds!
        picker = vtk.vtkPointPicker()
        picker.Pick(x, y, 0, renderer)

        if (pid := picker.GetPointId()) < 0:
            pid = None

        return picker.GetActor(), np.array(picker.GetPickPosition()), pid
    elif items == 'cells':
        # A cell picker does not work for polygonal data with non-planar
        # polygons!
        picker = vtk.vtkCellPicker()
        picker.Pick(x, y, 0, renderer)

        if (pid := picker.GetPointId()) < 0:
            pid = None

        if (cid := picker.GetCellId()) < 0:
            cid = None

        return (picker.GetActor(), np.array(picker.GetPickPosition()),
                pid, cid)
    else:
        raise ValueError(f"invalid pick style '{items}'")


# Currently this is a workaround and proof of concept of how to pick only
# the visible points of polygonal data. This should probably be a method of
# PolyData at some point.

def _pick(x, y, prop, *, iren=None):
    # Get the viewport that corresponds to the given location. What happens
    # if window coordinates are out of bounds?
    if iren is None:
        iren = _renwin.GetInteractor()

    renderer = iren.FindPokedRenderer(x, y)

    ids = vtk.vtkGenerateIds()
    ids.SetInputData(prop._vtk_polydata)
    ids.SetPointIds(True)
    ids.SetPointIdsArrayName('InputPointIds')
    ids.Update()

    vis = vtk.vtkSelectVisiblePoints()
    vis.SetRenderer(renderer)
    vis.SetInputData(ids.GetOutput())
    vis.Update()

    map = vtk.vtkPolyDataMapper()
    map.SetInputData(vis.GetOutput())

    act = vtk.vtkActor()
    act.SetMapper(map)

    picker = vtk.vtkPointPicker()
    picker.AddPickList(act)
    picker.SetPickFromList(True)
    picker.Pick(x, y, 0, renderer)

    ids = map.GetInput().GetPointData().GetArray('InputPointIds')
    id = ids.GetValue(picker.GetPointId())

    return id


def rgb(*spec, char=False):
    """ Get color by name.

    .. versionadded:: 1.1.0

    Parameters
    ----------
    *spec
        Name of color, either a web color name or a VTK color name.
    char : bool, optional
        By default color components are unsigned integers ranging from
        0 to 255. Passing :obj:`False` will return components as
        percentages, i.e., floating point values from the interval [0, 1].

    Returns
    -------
    rgb : list
        A three element list holding RGB color components.
    """
    if char:
        if len(spec) == 3:
            return [round(spec[0] * 255),
                    round(spec[1] * 255),
                    round(spec[2] * 255)]

        return vtk.vtkNamedColors().GetColor3ub(spec[0])

    if len(spec) == 3:
        return [spec[0] / 255, spec[1] / 255, spec[2] / 255]

    return vtk.vtkNamedColors().GetColor3d(spec[0])


def rgba(name, char=False):
    """ Get color by name.

    .. versionadded:: 1.1.0

    Parameters
    ----------
    name : str
        Name of color, either a web color name or a VTK color name.
    char : bool, optional
        By default color components are unsigned integers ranging from
        0 to 255. Passing :obj:`False` will return components as
        percentages, i.e., floating point values from the interval [0, 1].

    Returns
    -------
    rgba : list
        Four element list with RGBA color components. The component
        type depends on `char`.
    """
    if char:
        return vtk.vtkNamedColors().GetColor4ub(name)

    return vtk.vtkNamedColors().GetColor4d(name)


def show(width=1200, height=600, title=None, info=False, *, setup=None,
         lmbdown=None, lmbup=None, rmbdown=None, rmbup=None, keydown=None,
         keyup=None, mousemove=None):
    """ Start the VTK event loop.

    Open window for rendering and start the VTK render and event loop.
    This is a blocking function, code execution will not advance beyond
    it until the event loop stops. Interaction with displayed objects has
    to be triggered by mouse and keyboard events and corresponding event
    handlers, i.e., callback functions.

    Parameters
    ----------
    width, height : int, optional
        Window width and height in pixels.
    title : str, optional
        Window title.
    info : bool, optional
        Show rendering backend information.
    setup : list[callable], optional
        Functions for user interface setup that require access to the
        render window interactor, i.e., when adding widgets. Functions
        in this list are only executed once.
    lmbdown, lmbup : list[callable], optional
        Left mouse button press and release callbacks.
    rmbdown, rmbup : list[callable], optional
        Right mouse button press and release callbacks.
    keydown, keyup : list[callable], optional
        Key press and release callbacks.
    mousemove : list[callable], optional
        Mouse move callbacks.

    Notes
    -----
    Mouse button and keyboard events as well as mouse move events can be
    intercepted. Assign a list of callbacks to the corresponding keyword
    argument to register callback functions. If more than one callback is
    registered to an event, callbacks are executed in the given order.

    A callback function's signature has to be defined in the following way:

    .. py:function:: callback(iren, x: int, y: int, **kwargs)

        :param iren: Render window interactor.
        :type iren: vtkRenderWindowInteractor
        :param x: Display coordinates of the mouse cursor.
        :type x: int
        :param y: Display coordinates of the mouse cursor.
        :type y: int


    When activated the callback receives a handle to the affected render
    window via the corresponding render window interactor `iren` as well
    as the mouse cursor position inside this window in pixels.

    The `iren` argument can be used to query the status of modifier keys
    via its :meth:`GetShiftKey`, :meth:`GetControlKey`, and
    :meth:`GetAltKey` methods. In case of keyboard events, the pressed key
    can be queried by :meth:`GetKeySym`.

    An object itself can be used as callback when it implements the
    :meth:`__call__` method.

    Examples
    --------
    Display a cube. Pressing the space bar will make a screenshot of the
    current window. Since we do not care about the cursor position when
    the space bar was pressed the positional arguments `x` and `y` are
    collected in the `*args` argument and are ignored.

    .. code-block:: python

       import m3sh.vis as vis

       def key_press_callback(iren, *args, **kwargs):
           if iren.GetKeySym().lower() == 'space':
               vis.screenshot('box.png')

       vis.box([-1, -1, -1], [1, 1, 1], edges=True)
       vis.show(title='box', keydown=[key_press_callback])
    """
    # Global state variables that are modified in this function. Should
    # be reset when show() terminates.
    global _renderer, _renwin, _splash

    # This method should only be called once. It can be called again in
    # a script if the active window has been closed.
    if _renwin is not None:
        return

    # Create a window, set its size and title. Multisampling is turned
    # off because of transparent objects.
    _renwin = vtk.vtkRenderWindow()
    _renwin.SetSize(width, height)
    _renwin.SetWindowName(str(title))
    _renwin.SetMultiSamples(0)
    _renwin.SetAlphaBitPlanes(1)
    _renwin.SetNumberOfLayers(2)

    if _renderer is None:
        # Create default viewport. The canvas() function adds the new
        # viewport to the renderers of the _renwin render window.
        canvas()

    # Attach renderers to window. Each renderer is responsible for a
    # viewport inside the main render window.
    while _renderers:
        renderer = _renderers.pop()

        if not _renwin.HasRenderer(renderer):
            _renwin.AddRenderer(renderer)

        renderer.ResetCamera()
        renderer.ResetCameraClippingRange()

    # Set up the render window interactor with its customized trackball
    # interactor style.
    iren = vtk.vtkRenderWindowInteractor()
    iren.SetRenderWindow(_renwin)
    iren.SetInteractorStyle(_MouseInteractorStyle(lmbdown, lmbup,
                                                  rmbdown, rmbup,
                                                  keydown, keyup, mousemove))

    # Add to the list of all render window interactors. If no windows
    # are created by window(), this will be a 1-element list.
    _interactors.append(iren)

    # Calling this method later does not place the axes_widget at the
    # correct spot.
    _renwin.Render()

    # Set application window taskbar and dock icon.
    _app_icon(_renwin)

    # Camera orientation widget was introduced in VTK 9.1, alterantively
    # we can show an axis widget.
    if (vtk.vtkVersion.GetVTKMajorVersion() > 8
            and vtk.vtkVersion.GetVTKMinorVersion() > 0):
        # A reference to the widget has to be maintained to prevent it
        # from being garbage collected immediately.
        iren.axes_widget = vtk.vtkCameraOrientationWidget()

        if vtk.vtkVersion.GetVTKMinorVersion() > 5:
            repr = iren.axes_widget.GetRepresentation()
            repr.SetXAxisColor(colors.tomato)
            repr.SetYAxisColor(colors.lime_green)
            repr.SetZAxisColor(colors.cornflower)
            # repr.AnchorToLowerLeft()

        iren.axes_widget.SetParentRenderer(_renderer)
        iren.axes_widget.GetRepresentation().SetPadding(40, 40)
        iren.axes_widget.SquareResize()
        iren.axes_widget.SetEnabled(True)
    else:
        # Axes display in the lower left corner of each viewport. Only
        # shown in the active viewport, i.e., the one with mouse focus.
        iren.axes_widget = vtk.vtkOrientationMarkerWidget()
        iren.axes_widget.SetOrientationMarker(vtk.vtkAxesActor())
        iren.axes_widget.SetCurrentRenderer(_renderer)
        iren.axes_widget.SetInteractor(iren)
        iren.axes_widget.SetViewport(0.0, 0.0, 0.2, 0.2)
        # iren.axes_widget.SetSizeConstraintDimensionSizes(128, 256)
        # iren.axes_widget.SetShouldConstrainSize(True)
        iren.axes_widget.SetInteractive(False)
        iren.axes_widget.SetEnabled(True)

    # Details about OpenGL support and hardware acceleration. Printed on
    # the overlay viewport.
    if info:
        ren = _renderer

        if _splash is None:
            _splash = canvas(layer=1, interactive=False)
        else:
            canvas(_splash)

        display(f"VTK Version {vtk.vtkVersion.GetVTKVersion()}\n" +
                f"OpenGL support {_renwin.SupportsOpenGL()}\n" +
                f"Hardware acceleration {_renwin.IsDirect()}",
                x=0.8, y=.15, opacity=0.0, shadow=True)

        # The above canvas command modify the current viewport. Restore
        # the one that was active before showing the information.
        _renderer = ren
        _commands(terminal_only=True)

    # User interface setup that requires the render window interactor.
    # Those are not callbacks in the strict sense, only executed once.
    for func in (setup or []):
        func(iren)

    # Start the window interactor event loop. Closing the windows stops
    # the loop. Alternatively a more expensive polling loop can be used.
    iren.Start()

    # This is helpful in an interactive sessions in IPython. Also allows
    # us to call show() more than once in a script.
    _interactors.clear()
    _renderers.clear()

    _renwin = None
    _renderer = None
    _splash = None
    _help_message = None


def show_qt(width=1200, height=600, title=None, info=False, *, setup=None,
            lmbdown=None, lmbup=None, rmbdown=None, rmbup=None, keydown=None,
            keyup=None, mousemove=None, docks=None, menu=None, toolbar=None):
    """ Start the VTK event loop.

    Open window for rendering and start the VTK render and event loop.
    This is a blocking function, code execution will not advance beyond
    it until the event loop stops. Interaction with displayed objects has
    to be triggered by mouse and keyboard events and corresponding event
    handlers, i.e., callback functions.

    Parameters
    ----------
    width, height : int, optional
        Window width and height in pixels.
    title : str, optional
        Window title.
    info : bool, optional
        Show rendering backend information.
    setup : list[callable], optional
        Functions for user interface setup that require access to the
        render window interactor, i.e., when adding widgets. Functions
        in this list are only executed once.
    lmbdown, lmbup : list[callable], optional
        Left mouse button press and release callbacks.
    rmbdown, rmbup : list[callable], optional
        Right mouse button press and release callbacks.
    keydown, keyup : list[callable], optional
        Key press and release callbacks.
    mousemove : list[callable], optional
        Mouse move callbacks.

    Notes
    -----
    Mouse button and keyboard events as well as mouse move events can be
    intercepted. Assign a list of callbacks to the corresponding keyword
    argument to register callback functions. If more than one callback is
    registered to an event, callbacks are executed in the given order.

    A callback function's signature has to be defined in the following way:

    .. py:function:: callback(iren, x: int, y: int, **kwargs)

        :param iren: Render window interactor.
        :type iren: vtkRenderWindowInteractor
        :param x: Display coordinates of the mouse cursor.
        :type x: int
        :param y: Display coordinates of the mouse cursor.
        :type y: int


    When activated the callback receives a handle to the affected render
    window via the corresponding render window interactor `iren` as well
    as the mouse cursor position inside this window in pixels.

    The `iren` argument can be used to query the status of modifier keys
    via its :meth:`GetShiftKey`, :meth:`GetControlKey`, and
    :meth:`GetAltKey` methods. In case of keyboard events, the pressed key
    can be queried by :meth:`GetKeySym`.

    An object itself can be used as callback when it implements the
    :meth:`__call__` method.

    Examples
    --------
    Display a cube. Pressing the space bar will make a screenshot of the
    current window. Since we do not care about the cursor position when
    the space bar was pressed the positional arguments `x` and `y` are
    collected in the `*args` argument and are ignored.

    .. code-block:: python

       import m3sh.vis as vis

       def key_press_callback(iren, *args, **kwargs):
           if iren.GetKeySym().lower() == 'space':
               vis.screenshot('box.png')

       vis.box([-1, -1, -1], [1, 1, 1], edges=True)
       vis.show(title='box', keydown=[key_press_callback])
    """
    # Global state variables that are modified in this function. Should
    # be reset when show() terminates.
    global _renderer, _renwin, _splash

    # This method should only be called once. It can be called again in
    # a script if the active window has been closed.
    if _renwin is not None:
        return

    app = QtWidgets.QApplication([])
    win = QtWidgets.QMainWindow()

    vtk_widget = QVTKRenderWindowInteractor(win)
    win.setCentralWidget(vtk_widget)
    win.statusBar()

    # Set up the render window interactor with its customized trackball
    # interactor style.
    iren = vtk_widget.GetRenderWindow().GetInteractor()
    iren_style = _MouseInteractorStyle(lmbdown, lmbup, rmbdown, rmbup,
                                       keydown, keyup, mousemove)

    iren.SetInteractorStyle(iren_style)

    # Add to the list of all render window interactors. If no windows
    # are created by window(), this will be a 1-element list.
    _interactors.append(iren)

    # Create a window, set its size and title. Multisampling is turned
    # off because of transparent objects.
    _renwin = vtk_widget.GetRenderWindow()
    _renwin.SetMultiSamples(0)
    _renwin.SetAlphaBitPlanes(1)
    _renwin.SetNumberOfLayers(2)

    if _renderer is None:
        # Create default viewport. The canvas() function adds the new
        # viewport to the renderers of the _renwin render window.
        canvas()

    # Attach renderers to window. Each renderer is responsible for a
    # viewport inside the main render window.
    while _renderers:
        renderer = _renderers.pop()

        if not _renwin.HasRenderer(renderer):
            _renwin.AddRenderer(renderer)

        renderer.ResetCamera()
        renderer.ResetCameraClippingRange()

    # Calling this method later does not place the axes_widget at the
    # correct spot.
    _renwin.Render()

    # Set application window taskbar and dock icon.
    # _app_icon(_renwin)

    # Camera orientation widget was introduced in VTK 9.1, alterantively
    # we can show an axis widget.
    if (vtk.vtkVersion.GetVTKMajorVersion() > 8
            and vtk.vtkVersion.GetVTKMinorVersion() > 0):
        # A reference to the widget has to be maintained to prevent it
        # from being garbage collected immediately.
        iren.axes_widget = vtk.vtkCameraOrientationWidget()

        if vtk.vtkVersion.GetVTKMinorVersion() > 5:
            repr = iren.axes_widget.GetRepresentation()
            repr.SetXAxisColor(colors.tomato)
            repr.SetYAxisColor(colors.lime_green)
            repr.SetZAxisColor(colors.cornflower)
            # repr.AnchorToLowerLeft()

        iren.axes_widget.SetParentRenderer(_renderer)
        iren.axes_widget.GetRepresentation().SetPadding(40, 40)
        iren.axes_widget.SquareResize()
        iren.axes_widget.SetEnabled(True)
    else:
        # Axes display in the lower left corner of each viewport. Only
        # shown in the active viewport, i.e., the one with mouse focus.
        iren.axes_widget = vtk.vtkOrientationMarkerWidget()
        iren.axes_widget.SetOrientationMarker(vtk.vtkAxesActor())
        iren.axes_widget.SetCurrentRenderer(_renderer)
        iren.axes_widget.SetInteractor(iren)
        iren.axes_widget.SetViewport(0.0, 0.0, 0.2, 0.2)
        # iren.axes_widget.SetSizeConstraintDimensionSizes(128, 256)
        # iren.axes_widget.SetShouldConstrainSize(True)
        iren.axes_widget.SetInteractive(False)
        iren.axes_widget.SetEnabled(True)

    # Details about OpenGL support and hardware acceleration. Printed on
    # the overlay viewport.
    if info:
        ren = _renderer

        if _splash is None:
            _splash = canvas(layer=1, interactive=False)
        else:
            canvas(_splash)

        display(f"VTK Version {vtk.vtkVersion.GetVTKVersion()}\n" +
                f"OpenGL support {_renwin.SupportsOpenGL()}\n" +
                f"Hardware acceleration {_renwin.IsDirect()}",
                x=0.8, y=.15, opacity=0.0, shadow=True)

        # The above canvas command modify the current viewport. Restore
        # the one that was active before showing the information.
        _renderer = ren
        _commands(terminal_only=True)

    # User interface setup that requires the render window interactor.
    # Those are not callbacks in the strict sense, only executed once.
    for func in (setup or []):
        func(iren)

    # Start the window interactor event loop. Closing the windows stops
    # the loop. Alternatively a more expensive polling loop can be used.
    iren.Initialize()
    iren.Start()

    win.setWindowTitle(str(title))
    win.resize(width, height)

    for dock in (docks or []):
        win.addDockWidget(*dock(win))

    win.show()

    # # This is helpful in an interactive sessions in IPython. Also allows
    # # us to call show() more than once in a script.
    # _interactors.clear()
    # _renderers.clear()

    # _renwin = None
    # _renderer = None
    # _splash = None
    # _help_message = None

    sys.exit(app.exec())


def screenshot(filename, scale=1.0, window=None):
    """ Save the current framebuffer contents.

    Parameters
    ----------
    filename : str
        Name of PNG target file.
    scale : float, optional
        Scale factor.
    window : vtkRenderWindow, optional
        Window to grab.

    Notes
    -----
    Some display properties (for example the width of mesh edges) are given
    in screen units (i.e., pixels). This may give some unexpected results when
    using the `scale` argument to change the resolution of the saved image.
    """
    window = _renwin if window is None else window
    width, height = window.GetSize()

    filter = vtk.vtkResizingWindowToImageFilter()
    filter.SetInput(window)
    filter.SetInputBufferTypeToRGBA()
    filter.SetSize(int(scale*width), int(scale*height))
    # filter.Update()

    print(f"saving screenshot as {BOLD}{filename}{ENDC}", end=' ... ',
          flush=True)

    writer = vtk.vtkPNGWriter()
    writer.SetFileName(filename)
    writer.SetInputConnection(filter.GetOutputPort())
    writer.Write()

    print('done')


def update(*args, **kwargs):
    """ Update viewports.

    Some changes to actors require an explicit render requests. Use this
    function if changes are not displayed properly. Changes applied to
    external data structures that are sourced by VTK objects have to be
    communicated by invoking the corresponding :meth:`modified` method.

    Parameters
    ----------
    *args
        Variable length argument list.
    **kwargs
        Dictionary of keyword arguments.

    Notes
    -----
    This functions defines arguments (which are ignored) to make it directly
    usable as a callback function.
    """
    # Calling update() before a render window is created results in an
    # exception. Since a forced update is pointless in this situation, we
    # can safely ignore this problem.
    for iren in _interactors:
        iren.Render()


def process(*args, **kwargs):
    for iren in _interactors:
        iren.ProcessEvents()


def focus(prop):
    _renderer.ResetCamera(prop.GetBounds())


def aabb(points, opacity=0.15, edges=True, labels='dim', color=colors.snow):
    """ Axis aligned bounding box.

    Display axis aligned bounding box of `points` with annotation.

    Parameters
    ----------
    points : Prop or array_like, shape (..., 3)
        A collection of points in 3-space.
    opacity : float, optional
        Opacity of bounding box.
    edges : bool, optional
        Toggle edges of the bounding box.
    labels : str, optional
        Bounding box annotation. Either :obj:`None`, 'dim', 'minmax',
        or 'both'.
    color : array_like, shape (3,), optional
        Bounding box color.

    Returns
    -------
    PolyMesh
        Bounding box shape. Visual properties of the bounding box can be
        further customized via this instance object.
    """
    if isinstance(points, Prop):
        a, b = points.bounds
    else:
        points = np.atleast_2d(points).reshape(-1, 3, copy=False)

        a = np.min(points, axis=0)
        b = np.max(points, axis=0)

    if labels == 'both' or labels == 'minmax':
        label(a, f'({a[0]:.1f}, {a[1]:.1f}, {a[2]:.1f})', size=18)
        label(b, f'({b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f})', size=18)

    if labels == 'both' or labels == 'dim':
        scale = 0.075 * np.min(b-a)
        dx, dy, dz = b - a

        _put([b[0], b[1], a[2]], dx, f'{dx:.2f}', scale, axis='-x')
        _put([b[0], a[1], a[2]], dy, f'{dy:.2f}', scale, axis='y')
        _put([a[0], b[1], a[2]], dz, f'{dz:.2f}', scale, axis='z')

    cube = vtk.vtkCubeSource()
    cube.SetBounds(a[0], b[0],
                   a[1], b[1],
                   a[2], b[2])
    cube.Update()

    box = PolyMesh(cube.GetOutput())
    box.color = color
    box.opacity = opacity

    if edges:
        box.edges(style='lines', width=2, color=colors.ivory_black)

    add(box)
    return box


def box(a, b, opacity=1.0, edges=True, wireframe=False, color=colors.snow):
    """ Display box shape.

    Parameters
    ----------
    a, b : array_like, shape (3,)
        Lower and upper bounds of the box.
    opacity : float, optional
        Box opacity.
    edges : bool, optional
        Toggle edges of the box.
    wireframe : bool, optional
        Toggle wireframe display.
    color : array_like, shape (3,), optional
        RGB color triplet.

    Returns
    -------
    PolyMesh
        The corresponding polygonal shape representation. Visual properties
        of the box can be further customized via this instance object.
    """
    cube = vtk.vtkCubeSource()
    cube.SetBounds(a[0], b[0],
                   a[1], b[1],
                   a[2], b[2])
    cube.Update()

    box = PolyMesh(cube.GetOutput())
    box.color = color
    box.opacity = opacity
    box.wireframe = wireframe

    if edges:
        box.edges('lines')

    add(box)
    return box


def colorbar(object, x=0.1, y=0.1, horizontal=False):
    """ Display colorbar.

    Display visual representation of the lookup table associated with
    a render object.

    Parameters
    ----------
    object : Prop or vtkActor
        A render object.
    x, y : float, optional
        Horizontal and vertical position in normalized window coordinates.
    horizontal : bool, optional
        Orientation, either vertical (default) or horizontal.

    Returns
    -------
    LookupTable
        Visual representation of a lookup table.
    """
    colorbar = LookupTable(object, horizontal)
    colorbar.position = x, y

    add(colorbar)
    return colorbar


def _cross(origin, vector, normal, size=1.0, radius=0.025, resolution=6,
          red=colors.red, green=colors.green):
    """ Display coordinate system(s).

    All coordinate arrays may have a common number of batch axis prepended
    to their core shape.

    Parameters
    ----------
    origin : array_like, shape (..., 3)
        Stack of origin locations.
    x, y : array_like, shape (..., 3)
        Stack of coordinate system axis vectors.
    z : array_like, shape (..., 3), optional
        Stack of z-axis vectors.

    Returns
    -------
    Arrows
        Vector field prop.
    """
    try:
        points = [f.barycenter for f in origin]
    except AttributeError:
        points = origin

    points = np.reshape(points, (-1, 3))
    points = np.concatenate((points, points, points, points))

    vector = np.reshape(vector, (-1, 3))
    normal = np.reshape(normal, (-1, 3))
    rotvec = np.linalg.cross(normal, vector)

    grey = colors.dim_grey

    vectors = np.concatenate((vector, rotvec, -vector, -rotvec))
    veccols = np.concatenate((np.tile(red,   (len(vector), 1)),
                              np.tile(green, (len(vector), 1)),
                              np.tile(grey,  (len(vector), 1)),
                              np.tile(grey,  (len(vector), 1))))

    vf = _Arrows(points, vectors, radius, tip_radius=radius, tip_length=0.0,
                resolution=resolution)

    vf.size = size
    vf.colorize(veccols)

    add(vf)
    return vf

    # x = np.reshape(x, (-1, 3))
    # y = np.reshape(y, (-1, 3))

    # vectors = np.concatenate((x, -x, y, -y))
    # colors = np.concatenate((np.tile(red, (2*len(x), 1)),
    #                          np.tile(green, (2*len(y), 1))))

    # vf = Arrows(points, vectors, radius, tip_radius=radius, tip_length=0.0,
    #             resolution=resolution)
    # vf.size = size
    # vf.colorize(colors)

    # add(vf)
    # return vf


def display(message, x=0.05, y=0.95, size=14, color=colors.white,
            opacity=0.5, font='Courier', hjust='left', vjust='top',
            bold=False, italic=False, shadow=False, timeout=None):
    """ Display static text in the render window.

    Location of the displayed text is given in normalized window
    coordinates, i.e., relative to the width and height of the render
    window.

    Parameters
    ----------
    message : str
        The message to be displayed.
    x, y : float, optional
        Anchor point. Coordinates in the interval [0, 1].
    size : int, optional
        Font size.
    color : array_like, optional
        Text color.
    opacity : float, optional
        Background opacity value in the interval [0, 1].
    font : {'Arial', 'Courier', 'Times'}, optional
        Font family.
    hjust : {'left', 'center', 'right'}, optional
        Horizontal justification relative to the anchor point.
    vjust : {'bottom', 'center', 'top'}, optional
        Vertical justification relative to the anchor point.
    bold : bool, optional
        Bold text.
    italic : bool, optional
        Italic text.
    shadow : bool, optional
        Text shadow.
    timeout : int, optional
        Time in milliseconds until the text gets removed.

    Returns
    -------
    Prop
        The wrapped text actor.
    """
    text = vtk.vtkTextProperty()
    text.SetFontSize(size)
    text.SetFontFamilyAsString(font)
    text.SetColor(color)
    text.SetBold(bold)
    text.SetBackgroundColor(colors.black)
    text.SetBackgroundOpacity(opacity)
    # text.SetFrame(frame)
    text.SetItalic(italic)
    text.SetShadow(shadow)

    justification = {'left': 0,
                     'bottom': 0,
                     'center': 1,
                     'right': 2,
                     'top': 2}

    text.SetJustification(justification[hjust])
    text.SetVerticalJustification(justification[vjust])

    mapper = vtk.vtkTextMapper()
    mapper.SetInput(message)
    mapper.SetTextProperty(text)

    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    actor.GetPositionCoordinate().SetValue(x, y)

    if timeout is not None:
        def remove(iren, event):
            iren.DestroyTimer(timer)
            delete(actor)
            update()

        iren = _renwin.GetInteractor()
        timer = iren.CreateRepeatingTimer(timeout)
        iren.AddObserver('TimerEvent', remove)

    add(actor)
    return Prop(actor)


def _edges(mesh, width=1, color=colors.black):
    """ Mesh edge visualization.

    .. versionadded:: 1.1.0

    Parameters
    ----------
    mesh : Mesh
        Polygon mesh instance.
    width : int, optional
        Thickness of mesh edges in pixels.
    color : array_like, shape (3,), optional
        RGB color intensity triple.

    Returns
    -------
    PolyGraph
        Render object instance.

    See Also
    --------
    graph : general graph visualization
    """
    edges = [(int(h.origin), int(h.target)) for h in mesh._eiter()]
    return _graph((mesh.points, edges), width=width, color=color)


def _frame(origin, x, y, z=None, size=1.0, radius=0.025, resolution=6,
          red=colors.red, green=colors.green, blue=colors.blue):
    """ Display coordinate system(s).

    All coordinate arrays may have a common number of batch axis prepended
    to their core shape.

    Parameters
    ----------
    origin : array_like, shape (..., 3)
        Stack of origin locations.
    x, y : array_like, shape (..., 3)
        Stack of coordinate system axis vectors.
    z : array_like, shape (..., 3), optional
        Stack of z-axis vectors.

    Returns
    -------
    Arrows
        Vector field prop.
    """
    points = np.reshape(np.atleast_2d(origin), (-1, 3))

    if z is None:
        points = np.concatenate((points, points))

        vectors = np.concatenate((np.reshape(np.atleast_2d(x), (-1, 3)),
                                  np.reshape(np.atleast_2d(y), (-1, 3))))

        colors = np.concatenate((np.tile(red, (len(vectors)//2, 1)),
                                 np.tile(green, (len(vectors)//2, 1))))

    else:
        points = np.concatenate((points, points, points))

        vectors = np.concatenate((np.reshape(np.atleast_2d(x), (-1, 3)),
                                  np.reshape(np.atleast_2d(y), (-1, 3)),
                                  np.reshape(np.atleast_2d(z), (-1, 3))))

        colors = np.concatenate((np.tile(red, (len(vectors)//3, 1)),
                                 np.tile(green, (len(vectors)//3, 1)),
                                 np.tile(blue, (len(vectors)//3, 1))))

    vf = _Arrows(points, vectors, radius, 2.0 * radius, resolution=resolution)
    vf.size = size
    vf.colorize(colors)

    add(vf)
    return vf


def _graph(graph, style=None, width=4, color=colors.black):
    """ Graph visualization.

    .. versionadded:: 1.1.0

    Experimental support for graph plotting. The `graph` parameter
    is described in more detail in SciPy's :mod:`~scipy.sparse.csgraph`
    module

    Parameters
    ----------
    points : array_like
        Node coordinate array.
    graph : csr_matrix
        Combinatorial graph definition.
    color : array_like, shape (3, ), optional
        Edge color.

    Returns
    -------
    PolyGraph
        Polygonal graph instance.

    Notes
    -----
    Conversion from a dense matrix repesentation can be achieved
    via the :func:`~scipy.sparse.csgraph.csgraph_from_dense` utility
    function.
    """
    rengraph = _PolyGraph(graph)
    rengraph.color = color
    rengraph.edges(style, width)

    add(rengraph)
    return rengraph


def label(pos, text, size=12, opacity=1.0, color=colors.white):
    """ Display billboard text label.

    Text label that always faces the camera.

    Parameters
    ----------
    pos : array_like, shape (3,)
        Label position in space.
    text : str
        Text to be displayed.
    size : int, optional
        Font size.
    opacity : float, optional
        Label opacity.
    color : array_like, shape (3,), optional
        Label color.

    Returns
    -------
    Prop
        The created :class:`Prop` instance.
    """
    actor = vtk.vtkBillboardTextActor3D()
    actor.SetInput(text)
    actor.SetPosition(pos[0], pos[1], pos[2])
    actor.GetTextProperty().SetFontSize(size)
    actor.GetTextProperty().SetColor(color)
    actor.GetTextProperty().SetJustificationToCentered()
    actor.GetTextProperty().SetShadow(True)
    actor.GetTextProperty().SetBold(True)
    actor.GetTextProperty().SetOpacity(opacity)

    add(actor)
    return Prop(actor)


def mesh(mesh, show_orientation=True, color=colors.snow):
    """ Mesh visualization.

    Visualization of a polygonal mesh. The visual appearance of a mesh can
    be customized by using the methods and attributes of the returned object.

    Parameters
    ----------
    mesh : Mesh or 2-tuple
        A polygonal mesh instance or a 2-tuple holding vertex coordinates
        and face definitions.
    show_orientation : bool, optional
        Visualize face orientation by assiging a different color to back
        facing faces, i.e., faces whose vertices appear in clockwise
        orientation after projection.
    color : array_like, shape (3,), optional
        RGB color intensity triple.

    Returns
    -------
    PolyMesh
        Render object instance.
    """
    renmesh = PolyMesh(mesh)
    renmesh.color = color

    if show_orientation:
        renmesh.backface_color = rgb('crimson')

    add(renmesh)
    return renmesh


def _test():
    n = 100

    points = np.random.rand(n, 3) - 0.5
    vectors = np.random.rand(n, 3) - 0.5
    angles = np.pi * (0.1 + 0.3 * np.random.rand(n))
    radius = np.random.rand(n) * 0.1
    size = 0.05 * np.random.rand(n)
    color = np.random.rand(n)
    color3 = np.random.rand(n, 3)
    # color3 = np.zeros((n, 3))
    # color3[:, 0] = 1.0

    # glyphs = scatter(points, size=0.5, color=colors.cornflower)
    # glyphs.colorize(color)
    # glyphs.opacity = 0.5

    glyphs = splat(points, vectors, size=0.1)
    glyphs.colorize(color)
    glyphs.lookuptable((np.min(color), np.max(color)))
    # glyphs.scale(color)

    colorbar(glyphs)
    aabb(glyphs)

    # points = np.array([[0., 0., 0.],
    #                    [1., 0., 0.],
    #                    [2., 0., 0.]])

    # vectors = np.array([[0., 0., 1.],
    #                     [0., 0., 1.],
    #                     [0., 0., 1.]])

    # angles = np.array([0.4 * np.pi, 0.25 * np.pi, 0.1 * np.pi])
    # height = np.array([0.1, 0.1, 0.1])

    # glyph = cones(points, vectors, angles, radius=radius, double=True)
    # glyph.colorize(angles)

    # colorbar(glyph)
    # aabb(glyph)

    show()


def scatter(points, size=8, style='spheres', color=colors.dim_grey):
    """ Scatter plot.

    Point cloud visualization. Each point is represented as a sphere or cube
    of a given size.

    Parameters
    ----------
    points : array_like, shape (..., 3)
        Stack of point coordinates in 3-space.
    size : int or float, optional
        Point size in screen space or object space.
    style : {'points', 'spheres', 'sphere_glyph', 'cube_glyph'}, optional
        Display style. When displaying glyphs, `size` is the actual diameter
        in object space. Otherwise `size` is measured in pixels.
    color : array_like, shape (3, ), optional
        Color intensity triplet.

    Notes
    -----
    Non-array inputs are converted to arrays. If `points` is already of type
    :class:`~numpy.ndarray` its data buffer is shared with VTK. Use a copy of
    `points` to decouple storage.
    """
    # This should be a view object, enforced by setting copy to False. If not
    # possible ValueError is raised.
    points = np.atleast_2d(points).reshape(-1, 3, copy=False)

    if style == 'points' or style == 'spheres':
        pts = PolyData(points, verts=range(len(points)))

        # pts.prop.GetProperty().SetVertexVisibility(True)
        # pts.prop.GetProperty().SetVertexColor(color)

        # Vertex visibility still does not work as expected. Just change the
        # global object color instead. VTK displays all 'cell' definitions of
        # a polydata using the global object color.
        pts.prop.GetProperty().SetPointSize(size)
        pts.prop.GetProperty().SetColor(color)

        if style == 'spheres':
            pts.prop.GetProperty().SetRenderPointsAsSpheres(True)

        add(pts)
        return pts

    if style == 'sphere_glyph':
        source = _sphere_src()
    elif style == 'cube_glyph':
        source = _cube_src()
    else:
        raise ValueError()

    glyph = VertexGlyph.from_points(points, None, *source, name=None)
    glyph.scale = size
    glyph.color = color

    add(glyph)
    return glyph


def splat(points, vectors, scale=1.0, color=colors.snow):
    """ Point splatting.

    Display disks centered at `points`. Disks are parallel to the plane
    orthogonal to `vectors`.

    Parameters
    ----------
    points : array_like, shape (..., 3)
        Stack of point coordinates.
    vectors : array_like, shape (..., 3)
        Plane normal vectors, not necessarily of unit length.
    size : float, optional
        Disk radius.
    color : array_like, shape (3, ), optional
        Color specification.
    """
    points = np.atleast_2d(points).reshape(-1, 3, copy=False)
    vectors = np.atleast_2d(vectors).reshape(-1, 3, copy=False)

    if len(points) != len(vectors):
        raise ValueError()

    glyph = VertexGlyph.from_points(points, vectors, *_disk_src(), name=None)
    glyph.scale = scale
    glyph.color = color

    add(glyph)
    return glyph

    # splats = Disks(points, vectors)
    # splats.scale = scale
    # splats.color = color

    # add(splats)
    # return splats


def quiver(points, vectors, scale=1.0, color=colors.cornflower):
    """ Quiver plot.

    Display arrows at given point locations.

    Parameters
    ----------
    points : array_like, shape (..., 3)
        Stack of point coordinates in 3-space.
    vectors : array_like, shape (..., 3)
        Stack of corresponding vector coordinates in 3-space.
    scale : float, optional
        Global scale factor applied to each arrow. The length of
        displayed arrows is given by the 2-norm of corresponding
        vectors multiplied by the `scale` value.
    color : array_like, optional
        Color specification.

    Notes
    -----
    If `array_like` parameters are of type :class:`~numpy.ndarray` their
    data buffer is shared with VTK. Use copies to decouple storage.
    """
    points = np.atleast_2d(points).reshape(-1, 3, copy=False)
    vectors = np.atleast_2d(vectors).reshape(-1, 3, copy=False)

    if len(points) != len(vectors):
        raise ValueError()

    glyph = VertexGlyph.from_points(points, vectors, *_arrow_src(), name=None)
    glyph.scale = scale
    glyph.color = color

    add(glyph)
    return glyph

    # if arrows:
    #     vf = Arrows(points, vectors, radius, 2*radius, resolution=resolution)
    #     vf.scale = scale
    #     vf.color = color

    #     add(vf)
    #     return vf

    # origins = points
    # targets = points + vectors

    # n = len(points)
    # edges = ((i, i+n) for i in range(n))

    # pl = PolyGraph((np.append(origins, targets, axis=0), edges))
    # pl.edges(width=scale)
    # pl.color = color

    # add(pl)
    # return pl


def _vectors(points, vectors, size=1.0, resolution=6, color=colors.black):
    """ Alternative quiver plot.
    """
    try:
        points = [f.barycenter for f in points]
    except AttributeError:
        pass

    points = np.asarray(points)
    radius = 0.025 * size

    vf = _Arrows(points, vectors, radius, 2.0 * radius, resolution=resolution)
    vf.size = size
    vf.color = color

    add(vf)
    return vf


def _tetmesh(points, tets, color=colors.snow):
    renmesh = _TetrahedralMesh(points, tets)
    renmesh.color = color

    add(renmesh)
    return renmesh


def _contour(mesh, scalars, levels=10, width=2.0, style='-',
            color=(0.0, 0.0, 0.0)):
    """ Contour plot.

    Parameters
    ----------
    M
        Either indexed or halfedge based mesh representation.
    S : array_like, shape (n, )
        A scalar value for each vertex of the mesh.
    levels : int, optional
        Number of level sets to generate.
    width : float, optional
        Line width in screen units.
    style : str, optional
        Line style used to display level sets.
    color : array_like, shape (3, ), optional
        Global RGB intensity triplet used as line color.

    Returns
    -------
    vtkActor
        Corresponding actor object.
    """
    # Point and face array setup. Vertex coordinates and face definitions are
    # always given.
    point_array = vtk.vtkPoints()
    face_array = vtk.vtkCellArray()

    # Detect the input type. A halfedge mesh M or and indexed mesh M = (V,F)
    # is expected as input.
    try:
        M.nverts
    except AttributeError:
        try:
            V = M[0]
            F = M[1]
        except (TypeError, IndexError):
            msg = ('mesh(): expecting indexed mesh (V, F) or halfedge ' +
                   'mesh M as input!')
            raise ValueError(msg)
        else:
            # The indexed mesh case. Fill vertex and face arrays. Texture
            # information on the face level is ignored.
            for v in V:
                try:
                    point_array.InsertNextPoint(v[0], v[1], v[2])
                except IndexError:
                    point_array.InsertNextPoint(v[0], v[1], 0.0)

            for f in F:
                face = vtk.vtkIdList()
                for vdef in f:
                    try:
                        face.InsertNextId(vdef[0])
                    except (TypeError, IndexError):
                        face.InsertNextId(vdef)
                face_array.InsertNextCell(face)
    else:
        # The halfedge mesh case. The variables nverts and nfaces have
        # already been set.
        for v in M.vertices():
            p = v.point
            try:
                point_array.InsertNextPoint(p[0], p[1], p[2])
            except IndexError:
                point_array.InsertNextPoint(p[0], p[1], 0.0)

        for f in M.faces():
            face = vtk.vtkIdList()
            for v in f.vertices():
                face.InsertNextId(v.index)
            face_array.InsertNextCell(face)

    polyData = vtk.vtkPolyData()
    polyData.SetPoints(point_array)
    polyData.SetPolys(face_array)

    float_array = vtk.vtkFloatArray()
    float_array.SetNumberOfComponents(1)

    for val in S:
        float_array.InsertNextTuple1(val)

    polyData.GetPointData().SetScalars(float_array)

    contour = vtk.vtkContourFilter()
    contour.SetInputData(polyData)
    contour.GenerateValues(levels, np.min(S), np.max(S))

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(contour.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.SetPickable(False)
    actor.GetProperty().SetLineWidth(width)
    actor.GetProperty().SetColor(color[0], color[1], color[2])

    if '=' in style:
        actor.GetProperty().SetRenderLinesAsTubes(True)

    add(actor)
    return actor


def _silhouette(object, width=1, style=None, color=colors.black):
    """
    """
    # # Point and face array setup. Vertex coordinates and face definitions are
    # # always given.
    # point_array = vtk.vtkPoints()
    # face_array = vtk.vtkCellArray()

    # # Detect the input type. A halfedge mesh M or and indexed mesh M = (V,F)
    # # is expected as input.
    # try:
    #     nverts = M.nvertices
    #     nfaces = M.nfaces
    # except AttributeError:
    #     try:
    #         V = M[0]
    #         F = M[1]
    #     except (TypeError, IndexError):
    #         msg = ('mesh(): expecting indexed mesh (V, F) or halfedge ' +
    #                'mesh M as input!')
    #         raise ValueError(msg)
    #     else:
    #         for v in V:
    #             try:
    #                 point_array.InsertNextPoint(v[0], v[1], v[2])
    #             except IndexError:
    #                 point_array.InsertNextPoint(v[0], v[1], 0.0)

    #         for f in F:
    #             face = vtk.vtkIdList()
    #             for vdef in f:
    #                 try:
    #                     face.InsertNextId(vdef[0])
    #                 except (TypeError, IndexError):
    #                     face.InsertNextId(vdef)
    #             face_array.InsertNextCell(face)

    #         nverts = len(V)
    #         nfaces = len(F)
    # else:
    #     for v in M.vertices():
    #         p = v.point
    #         try:
    #             point_array.InsertNextPoint(p[0], p[1], p[2])
    #         except IndexError:
    #             point_array.InsertNextPoint(p[0], p[1], 0.0)

    #     for f in M.faces():
    #         if not f.isdeleted():
    #             face = vtk.vtkIdList()
    #             for v in f.vertices():
    #                 face.InsertNextId(v.index)
    #             face_array.InsertNextCell(face)

    # polyData = vtk.vtkPolyData()
    # polyData.SetPoints(point_array)
    # polyData.SetPolys(face_array)

    silhouette = vtk.vtkPolyDataSilhouette()

    if isinstance(object, Prop):
        object = object._vtk_polydata

    if isinstance(object, vtk.vtkPolyData):
        silhouette.SetInputData(object)
    else:
        # Create input polydata...
        pass

    silhouette.SetCamera(_renderer.GetActiveCamera())
    silhouette.SetEnableFeatureAngle(False)
    silhouette.SetBorderEdges(True)
    # silhouette.Update()

    # polydata = PolyData(silhouette.GetOutput())
    # polydata.color = color

    # if width is not None:
    #     polydata._vtk_prop.GetProperty().SetLineWidth(width)

    # if style == 'lines':
    #     polydata._vtk_prop.GetProperty().SetRenderLinesAsTubes(False)
    # elif style == 'tubes':
    #     polydata._vtk_prop.GetProperty().SetRenderLinesAsTubes(True)

    # add(polydata)
    # return polydata

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(silhouette.GetOutputPort())
    mapper.SetResolveCoincidentTopologyToPolygonOffset()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    # actor.SetPickable(False)

    if color is not None:
        actor.GetProperty().SetColor(color)

    if width is not None:
        actor.GetProperty().SetLineWidth(width)

    if style == 'lines':
        actor.GetProperty().SetRenderLinesAsTubes(False)
    elif style == 'tubes':
        actor.GetProperty().SetRenderLinesAsTubes(True)

    add(actor)
    return Prop(actor)


def _cones_old(points, vectors, angle=None, radius=None, height=None,
          color=colors.snow, double=False, cap=False, resolution=24):
    """ Cone rendering.

    Render cones with apices at the specified locations using the given
    vectors as cone axis. Cone shapes are defined by two sequences
    specifiying either cone angles, base radius, or cone height.

    Parameters
    ----------
    points : array_like, shape (n, 3)
        Array of cone apices.
    vectors : array_like, shape (n, 3)
        Array of cone axes.
    angle : array_like of shape (n, ) or float
    radius : array_like of shape (n, ) or float
    height : array_like of shape (n, ) or float
    color : array_like, shape (3, ), optional
        Object color.
    double : bool, optional
        :obj:`True` to generate double cones.
    cap : bool, optional
        :obj:`True` to close cones along their base.
    resolution : int, optional
        Number of vertices of base polygon.

    Returns
    -------
    ConeField
        The generated assembly of cones.

    Note
    ----
    In contrast to cone geometry, color cannot be specified on a per cone
    level, there is only one color for all cones in the assembly.
    """
    if len(points) != len(vectors):
        raise ValueError("array shapes don't match")

    if angle is not None:
        if np.ndim(angle) == 0:
            angle = len(points) * [angle]
        else:
            if len(angle) != len(points):
                raise ValueError("array shapes don't match")

        # If there is an angle greater than 90 degrees the corresponding
        # axis should be inverted and the angle replaced by 180 - angle.
        for i, alpha in enumerate(angle):
            if alpha > 0.5 * np.pi:
                raise ValueError(f'angle out of range, got {alpha}')

                # This fix messes with the input data and produces side
                # effects. The data should be prepared properly before
                # visualization.
                angle[i] = np.pi - alpha
                vectors[i] *= -1.0
            elif alpha < 0.0:
                raise ValueError('angle has to be non-negative')

    if radius is not None:
        if np.ndim(radius) == 0:
            radius = len(points) * [radius]
        else:
            if len(radius) != len(points):
                raise ValueError("array shapes don't match")

    if height is not None:
        if np.ndim(height) == 0:
            height = len(points) * [height]
        else:
            if len(height) != len(points):
                raise ValueError("array shapes don't match")

    conefield = _ConeField(points, vectors, angle, radius, height,
                          double, cap, resolution)
    conefield.color = color

    add(conefield.prop)
    return conefield


def _cones(points, vectors, angle=None, radius=None, height=None,
          color=colors.snow, double=False, cap=False, resolution=24):
    """ Cone rendering.
    """
    if len(points) != len(vectors):
        raise ValueError("array shapes don't match")

    if angle is not None:
        if np.ndim(angle) == 0:
            angle = len(points) * [angle]
        else:
            if len(angle) != len(points):
                raise ValueError("array shapes don't match")

        # If there is an angle greater than 90 degrees the corresponding
        # axis should be inverted and the angle replaced by 180 - angle.
        for i, alpha in enumerate(angle):
            if alpha > 0.5 * np.pi:
                raise ValueError(f'angle out of range, got {alpha}')

                # This fix messes with the input data and produces side
                # effects. The data should be prepared properly before
                # visualization.
                angle[i] = np.pi - alpha
                vectors[i] *= -1.0
            elif alpha < 0.0:
                raise ValueError('angle has to be non-negative')

    if radius is not None:
        if np.ndim(radius) == 0:
            radius = len(points) * [radius]
        else:
            if len(radius) != len(points):
                raise ValueError("array shapes don't match")

    if height is not None:
        if np.ndim(height) == 0:
            height = len(points) * [height]
        else:
            if len(height) != len(points):
                raise ValueError("array shapes don't match")

    cones = _Cones(points, vectors, angle, radius, height, double,
                  cap, resolution)

    cones.color = color

    add(cones)
    return cones


def _plot(P, width=2.0, size=6.0, style='-', color=(0.25, 0.25, 0.25)):
    """ Polyline plotting.

    Parameters
    ----------
    P : array_like, shape (n, 3)
        Coordinate array of vertices.
    width : float
        Width of line segments in screen units.
    size: float
        Marker size in screen units.
    style : string
        A combination of '.', 'o', '-', and '='.
    color : array_like, shape (3, )
        RGB color triplet for all line segments and markers.

    Returns
    -------
    vtkActor
        The corresponding actor object.
    """
    idx = len(P) * [-1]
    j = 0

    points = vtk.vtkPoints()
    verts = vtk.vtkCellArray()

    for i, p in enumerate(P):
        if not np.any(np.isnan(p)):
            points.InsertNextPoint(*p)

            vert = vtk.vtkIdList()
            vert.InsertNextId(j)
            verts.InsertNextCell(vert)

            idx[i] = j
            j += 1

    lines = vtk.vtkCellArray()

    for i in range(len(P)-1):
        if idx[i] > -1 and idx[i+1] > -1:
            line = vtk.vtkIdList()
            line.InsertNextId(idx[i])
            line.InsertNextId(idx[i+1])
            lines.InsertNextCell(line)

    polyData = vtk.vtkPolyData()
    polyData.SetPoints(points)

    if ('o' in style) or ('.' in style): polyData.SetVerts(verts)
    if ('-' in style) or ('=' in style): polyData.SetLines(lines)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(polyData)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.SetPickable(False)
    actor.GetProperty().SetLineWidth(width)
    actor.GetProperty().SetPointSize(size)
    actor.GetProperty().SetColor(color[0], color[1], color[2])

    if 'o' in style: actor.GetProperty().SetRenderPointsAsSpheres(True)
    if '=' in style: actor.GetProperty().SetRenderLinesAsTubes(True)

    add(actor)
    return actor


def _circle(center, normal, radius):
    """
    """
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(center))

    data = vtk.vtkPolyData()
    data.SetPoints(points)
    data.GetPointData().SetNormals(numpy_to_vtk(normal))
    data.GetPointData().SetScalars(numpy_to_vtk(radius))

    circle = vtk.vtkArcSource()
    circle.SetCenter(0.0, 0.0, 0.0)
    circle.SetNormal(1.0, 0.0, 0.0)
    circle.SetPolarVector(0.0, 1.0, 0.0)
    circle.SetAngle(360.0)
    circle.SetUseNormalAndAngle(True)
    circle.SetResolution(60)
    # circle.Update()

    glyph = vtk.vtkGlyph3D()
    glyph.SetInputData(data)
    glyph.SetSourceConnection(circle.GetOutputPort())

    glyph.OrientOn()
    glyph.SetVectorModeToUseNormal()

    glyph.ScalingOn()
    glyph.SetScaleModeToScaleByScalar()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(glyph.GetOutputPort())
    mapper.SetScalarModeToUsePointData()
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.SetPickable(False)

    add(actor)
    return actor, data


def _cylinder(a, b, radius, opacity=1.0, resolution=64, cap=False,
             color=colors.grey):
    """ Cylinder shape.

    Display cylinder with axis starting at point `a` and ending at
    point `b`

    Parameters
    ----------
    a : array_like, shape (3, )
        First point on cylinder axis.
    b : array_like, shape (3, )
        Last point on cylinder axis.
    radius : float
        Cylinder radius.
    opacity : float, optional
        Cylinder opacity.
    resolution : int, optional
        Number of sides.
    cap : bool, optional
        If :obj:`True` the cylinder is closed.
    color : array_like, shape (3, ), optional
        RGB color triplet.

    Returns
    -------
    PolyData
        The corresponding polygonal shape representation.
    """
    line = vtk.vtkLineSource()
    line.SetPoint1(a[0], a[1], a[2])
    line.SetPoint2(b[0], b[1], b[2])

    filter = vtk.vtkTubeFilter()
    filter.SetInputConnection(line.GetOutputPort())
    filter.SetRadius(radius)
    filter.SetNumberOfSides(resolution)
    filter.SetCapping(cap)
    # filter.SetSidesShareVertices(False)
    filter.Update()

    tube = PolyData(filter.GetOutput())
    tube.color = color
    tube.opacity = opacity

    add(tube)
    return tube


def _sphere(center, radius, opacity=1.0, resolution=24, color=colors.snow):
    """ Sphere shape.

    Covenience function that displays a sphere with given center and
    radius.

    Parameters
    ----------
    center : array_like, shape (3, )
        Sphere center.
    radius : float
        Sphere radius.
    opacity : float, optional
        Opacity value.
    resolution : int, optional
        Angle discretization.
    color : array_like, shape (3, ), optional
        RGB color triplet.

    Returns
    -------
    PolyData
        The corresponding polygonal shape representation.
    """
    sphere = vtk.vtkSphereSource()
    sphere.SetCenter(center[0], center[1], center[2])
    sphere.SetRadius(radius)
    sphere.SetThetaResolution(resolution)
    sphere.SetPhiResolution(resolution)
    sphere.Update()

    ball = PolyMesh(sphere.GetOutput())
    ball.color = color
    ball.opacity = opacity
    ball.shading = 'gouraud'

    # Need a canvas to access the current camera...
    # ball.silhouette()

    add(ball)
    return ball


def _aabb_grid(points):
    # Axis aligned bounding box with grid in coordinate planes... needs
    # more work!
    if isinstance(points, Prop):
        a, b = points.bounds
    else:
        points = np.atleast_2d(points).reshape(-1, 3, copy=False)

        a = np.min(points, axis=0)
        b = np.max(points, axis=0)

    grid = vtk.vtkGridAxesActor3D()
    grid.GetProperty().SetColor(colors.black)
    grid.SetGridBounds(a[0], b[0],
                       a[1], b[1],
                       a[2], b[2])

    add(grid)
    return grid


def _app_icon(window, file='m3sh.png'):
    """
    """
    reader_factory = vtk.vtkImageReader2Factory()
    reader_factory.SetGlobalWarningDisplay(False)
    reader = reader_factory.CreateImageReader2(file)

    if reader is not None:
        reader.SetFileName(file)
        reader.Update()

        window.SetIcon(reader.GetOutput())


def _generic_lut(range=(0.0, 1.0), gradient='Brewer Diverging Spectral (11)',
                 size=128, logscale=False, below=None, above=None, nan=None):
    """ Generate lookup table.

    Generate ordinal or categorical lookup table depending on the `gradient`
    value.

    Parameters
    ----------
    range : (float, float), optional
        The valid range of scalar input.
    gradient : str, optional
        Name of color gradient or color series. Discrete color series
        produce ordinal lookup tables.
    size : int, optional
        Number of table values. Has no effect when using a predefined
        discrete color series.
    logscale : bool, optional
        Toggle logarithmic scaling.
    below : array_like, shape (3,) or (4,), optional
        RGB(A) color intensities for scalars below table range.
    above : array_like, shape (3,) or (4,), optional
        RGB(A) color intensities for scalars above table range.
    nan : array_like, shape (3,) or (4,), optional
        RGB(A) color intensities for NaN scalars.

    Returns
    -------
    vtkLookupTable
        The generated ordinal lookup table instance.
    """
    if gradient in {'default', 'hot', 'cool', 'jet', 'grey', 'gray'}:
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(size)

        if gradient == 'hot':
            lut.SetHueRange(0, 1/6)
            lut.SetSaturationRange(1, 0.5)
            lut.SetValueRange(1, 1)
        elif gradient == 'cool':
            lut.SetHueRange(0.49, 0.6)
            lut.SetSaturationRange(1, 0.1)
            lut.SetValueRange(0.55, 1)
        elif gradient == 'jet':
            lut.SetHueRange(2/3, 0)
            lut.SetSaturationRange(1, 1)
            lut.SetValueRange(1, 1)
        elif gradient == 'grey' or gradient == 'gray':
            lut.SetHueRange(0, 0)
            lut.SetSaturationRange(0, 0)
            lut.SetValueRange(0, 1)

        lut.Build()
    else:
        series = vtk.vtkColorSeries()
        series.SetColorSchemeByName(gradient)

        lut = series.CreateLookupTable(series.ORDINAL)

    lut.SetTableRange(range[0], range[1])

    if logscale:
        lut.SetScaleToLog10()

    if nan is not None:
        color = [0., 0., 0., 1.]
        color[:len(nan)] = nan

        lut.SetNanColor(color)

    if below is not None:
        color = [0., 0., 0., 1.]
        color[:len(below)] = below

        lut.SetBelowRangeColor(color)
        lut.SetUseBelowRangeColor(True)

    if above is not None:
        color = [0., 0., 0., 1.]
        color[:len(above)] = above

        lut.SetAboveRangeColor(color)
        lut.SetUseAboveRangeColor(True)

    return lut


def _tweak_lut(lut, range=None, gradient=None, size=None, logscale=None,
               **kwargs):
    """ Modify ordinal lookup table.

    An objects lookup table determines how entries of a scalar array
    are translated to color values. Lookup tables have no effect when
    directly mapping RGB color values.

    Parameters
    ----------
    range : (float, float), optional
        The valid range of scalar input.
    gradient : str, optional
        Name of color gradient or color series. Smooth color gradients are
        defined by the identifiers 'hot', 'cool', 'jet', and 'grey'.
    size : int, optional
        Size of lookup table, i.e., the number of colors. Has no effect
        when using a predefined discrete color series.
    logscale : bool, optional
        Switch between linear and logarithmic scale.

    Keyword arguments
    -----------------
    below : array_like, optional
        RGB or RGBA color for scalars below the specified range.
    above: array_like, optional
        RGB or RGBA color for scalars above the specified range.
    nan : array_like, optional
        RGB or RGBA color for NaN scalar values.

    Notes
    -----
    If provied, out of range values are marked with the `below`, `above`,
    and `nan` colors. Not that those colors also have an alpha intensity
    value to control opacity.

    Any arguments not provided have no affect on the corresponding lookup
    table property!
    """
    lut.SetIndexedLookup(False)

    if gradient in {'hot', 'cool', 'jet', 'grey', 'gray'}:
        if gradient == 'hot':
            lut.SetHueRange(0, 1/6)
            lut.SetSaturationRange(1, 0.5)
            lut.SetValueRange(1, 1)
        elif gradient == 'cool':
            lut.SetHueRange(0.49, 0.6)
            lut.SetSaturationRange(1, 0.1)
            lut.SetValueRange(0.55, 1)
        elif gradient == 'jet':
            lut.SetHueRange(2/3, 0)
            lut.SetSaturationRange(1, 1)
            lut.SetValueRange(1, 1)
        elif gradient == 'grey' or gradient == 'gray':
            lut.SetHueRange(0, 0)
            lut.SetSaturationRange(0, 0)
            lut.SetValueRange(0, 1)

        lut.ForceBuild()
    elif gradient == 'default':
        # This should reset the color gradient to some default value.
        # Currently does nothing.
        pass
    elif gradient is None:
        pass
    else:
        series = vtk.vtkColorSeries()
        series.SetColorSchemeByName(gradient)
        series.BuildLookupTable(lut, series.ORDINAL)

    if range is not None:
        lut.SetTableRange(range[0], range[1])

    if logscale is not None:
        if logscale:
            lut.SetScaleToLog10()
        else:
            lut.SetScaleToLinear()

    if size is not None:
        # Setting the size of a lookup table has no effect when using
        # a discrete color scheme.
        lut.SetNumberOfTableValues(size)

    # Not passing a keyword argument will not alter the corresponding
    # setting. Passing a None value disables the corresponding feature.
    if 'below' in kwargs:
        if (below := kwargs['below']) is not None:
            color = [0., 0., 0., 1.]
            color[:len(below)] = below

            lut.SetBelowRangeColor(color)
            lut.SetUseBelowRangeColor(True)
        else:
            lut.SetUseBelowRangeColor(False)

    if 'above' in kwargs:
        if (above := kwargs['above']) is not None:
            color = [0., 0., 0., 1.]
            color[:len(above)] = above

            lut.SetAboveRangeColor(color)
            lut.SetUseAboveRangeColor(True)
        else:
            lut.SetUseAboveRangeColor(False)

    if (nan := kwargs.get('nan')) is not None:
        color = [0., 0., 0., .5]
        color[:len(nan)] = nan

        lut.SetNanColor(color)


def _tweak_categorical_lut(lut, values, labels=None, colors=None, **kwargs):
    """ Modify categorial lookup table.

    An objects lookup table determines how entries of a scalar array
    are translated to color values. Lookup tables have no effect when
    directly mapping RGB color values.

    Parameters
    ----------
    values : list
        Annotated values. Values not contained in this list are assigned
        the NaN color.
    labels : list, optional
        Label for each entry of the `values` list.
    colors : str, optional
        Color series name.

    Keyword arguments
    -----------------
    nan : array_like, optional
        RGB or RGBA color for out of bounds values.
    """
    lut.SetIndexedLookup(True)

    if colors is not None:
        series = vtk.vtkColorSeries()
        series.SetColorSchemeByName(colors)
        series.BuildLookupTable(lut, series.CATEGORICAL)

    if labels is None:
        labels = values

    variants = vtk.vtkVariantArray()
    strings = vtk.vtkStringArray()

    for value, label in zip(values, labels, strict=True):
        variants.InsertNextValue(value)
        strings.InsertNextValue(str(label))

    lut.SetAnnotations(variants, strings)

    if (nan := kwargs.get('nan')) is not None:
        color = [0., 0., 0., .5]
        color[:len(nan)] = nan

        lut.SetNanColor(color)


def _plane():
    # Background xy construction plane. A textured plane with less
    # resolution would be better...
    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(-1000, -1000, 0)        # Bottom-left corner
    plane.SetPoint1( 1000, -1000, 0)        # Bottom-right corner
    plane.SetPoint2(-1000,  1000, 0)        # Top-left corner
    plane.SetResolution(100, 100)           # Resolution of the grid

    planeMapper = vtk.vtkPolyDataMapper()
    planeMapper.SetInputConnection(plane.GetOutputPort())

    planeActor = vtk.vtkActor()
    planeActor.SetMapper(planeMapper)
    planeActor.GetProperty().SetColor(0.75, 0.75, 0.75) # Gray color
    planeActor.GetProperty().SetRepresentationToWireframe()
    planeActor.GetProperty().SetLineWidth(1)
    planeActor.GetProperty().SetOpacity(0.5)

    add(planeActor)

    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(-1000, -1000, 0)        # Bottom-left corner
    plane.SetPoint1( 1000, -1000, 0)        # Bottom-right corner
    plane.SetPoint2(-1000,  1000, 0)        # Top-left corner
    plane.SetResolution(1000, 1000)         # Resolution of the grid

    planeMapper = vtk.vtkPolyDataMapper()
    planeMapper.SetInputConnection(plane.GetOutputPort())

    planeActor = vtk.vtkActor()
    planeActor.SetMapper(planeMapper)
    planeActor.GetProperty().SetColor(0.5, 0.5, 0.5) # Gray color
    planeActor.GetProperty().SetRepresentationToWireframe()
    planeActor.GetProperty().SetOpacity(0.1)

    add(planeActor)

    line = vtk.vtkLineSource()
    line.SetPoint1(-1000, 0, 0)
    line.SetPoint2( 1000, 0, 0)

    lineMapper = vtk.vtkPolyDataMapper()
    lineMapper.SetInputConnection(line.GetOutputPort())

    lineActor = vtk.vtkActor()
    lineActor.SetMapper(lineMapper)
    lineActor.GetProperty().SetColor(0.9, 0.1, 0.1)
    lineActor.GetProperty().SetLineWidth(2)

    add(lineActor)

    line = vtk.vtkLineSource()
    line.SetPoint1(0, -1000, 0)
    line.SetPoint2(0,  1000, 0)

    lineMapper = vtk.vtkPolyDataMapper()
    lineMapper.SetInputConnection(line.GetOutputPort())

    lineActor = vtk.vtkActor()
    lineActor.SetMapper(lineMapper)
    lineActor.GetProperty().SetColor(colors.gold)
    lineActor.GetProperty().SetLineWidth(2)

    add(lineActor)


def _spheres(C, r):
    """
    Visualize points at given (x,y,z) locations as spheres of a given radius
    and color. Unless you need differently sized point markers you should use
    scatter2() instead.

    Parameters
    ----------
    X, Y, Z : array_like
        Coordinate arrays need to be of the same shape.
    size : array_like
        A single scalar value used as radius for all spheres. To specify individual
        radii size needs to be of the same shape as the coordinate arrays.
    color : array_like
        Color intensity triplet(s). A single triplet specifies a global color
        for all points. To specify colors on a per point basis the last axis of
        col needs to hold color intensity triplets and each intensity channel
        col[..., i], i = 0,1,2, needs to be of the same shape as X, Y, and Z.
    scalar : array_like
        Scalar data associated with points, one scalar per point, i.e., the shape
        of the scalar data needs to match the match of X, Y, and Z. If specified
        color mapping based on scalar values takes precedence of direct coloring
        using the color array.
    cmap : string
        Color map identifier. Only used when scalar data is given. Invalid values
        prevents scalar based color mapping.

    Returns
    -------
    actor :
        A vtk actor.

    """
    # In case the input is given as lists of lists etc. Won't change anything
    # if the input are already ndarrays (no copying or other overhead incurred).
    # C = np.asarray(C)
    # r = np.asarray(r)

    # assert len(C) == len(r)

    # Prepare the colors and the corresponding mapper
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetScalarModeToUsePointFieldData()

    # Build the vtk representation of the point cloud
    points = vtk.vtkPoints()
    for x in C:
        points.InsertNextPoint(x[0], x[1], x[2])

    radius = vtk.vtkFloatArray()
    radius.SetName('glyph_size')
    radius.SetNumberOfComponents(1)

    for x in r:
        radius.InsertNextTuple1(x)

    # Create a polydata to store everything in
    polyData = vtk.vtkPolyData()
    polyData.SetPoints(points)
    polyData.GetPointData().AddArray(radius)
    polyData.GetPointData().SetActiveScalars('glyph_size')

    # The source shape used for glyphs. If rendering is too slow when there
    # is a large number of glyphs, the resolution of each sphere can be
    # reduced.
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(1.0)
    sphere.SetThetaResolution(20)
    sphere.SetPhiResolution(15)
    sphere.Update()

    glyph = vtk.vtkGlyph3D()
    glyph.SetInputData(polyData)
    glyph.SetSourceConnection(sphere.GetOutputPort())
    glyph.ScalingOn()
    glyph.SetScaleModeToScaleByScalar()

    mapper.SetInputConnection(glyph.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.SetPickable(False)

    add(actor)
    return actor


# def tree(boxes):
#     tree = BoxArray(boxes)
#     tree.opacity = 0.5

#     for actor in tree.prop.GetParts():
#         actor.GetProperty().SetEdgeVisibility(True)

#     add(tree)
#     return tree


def _put(pos, dim, text, scale=1.0, opacity=0.75, axis='x', follow=False,
         color=colors.black):
    """ Text annotation.

    Puts the given text at a certain location. The text orientation
    remains static or it can follow the camera.

    Parameters
    ----------
    pos : array_like, shape (3,)
        Text location.
    dim : float
        Text dimension.
    text : str
        Text to be displayed.
    scale : float, optional
        Scale factor.
    opacity : float, optional
        Text opacity.
    axis : str, optional
        Text orientation, no effect when `follow` evaluates to :obj:`True`.
    follow : bool, optional
        :obj:`True` orients the text such that is always faces the camera.
    color : array_like, shape (3,), optional
        RGB triplet of color intensities.

    Returns
    -------
    Prop
        The created :class:`Prop` instance.
    """
    vector_text = vtk.vtkVectorText()
    vector_text.SetText(text)
    vector_text.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(vector_text.GetOutput())

    # An actor has its own GetBounds() method that takes the actor's
    # transformation into account.
    bounds = mapper.GetBounds()

    # In its untransformed state the text is aligned along the positive
    # x-axis in the z=0 plane starting at the origin.
    dx = scale * (bounds[1] - bounds[0])
    dy = scale * (bounds[3] - bounds[2])
    dz = scale * (bounds[5] - bounds[4])

    if follow:
        actor = vtk.vtkFollower()
        actor.SetMapper(mapper)
        actor.SetCamera(_renderer.GetActiveCamera())

        if axis == '-x':
            actor.SetPosition(pos[0] - 0.5*dim, pos[1], pos[2])
        elif axis == 'y':
            actor.SetPosition(pos[0], pos[1] + 0.5*dim, pos[2])
        elif axis == 'z':
            actor.SetPosition(pos[0], pos[1], pos[2] + 0.5*dim)
    else:
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        if axis == '-x':
            actor.SetOrientation(90.0, 0.0, 180.0)
            actor.SetPosition(pos[0] - 0.5*(dim-dx), pos[1], pos[2])
        elif axis == 'y':
            actor.SetOrientation(90.0, 0.0, 90.0)
            actor.SetPosition(pos[0], pos[1] + 0.5*(dim-dx), pos[2])
        elif axis == 'z':
            actor.SetOrientation(0.0, -90.0, 270.0)
            actor.SetPosition(pos[0], pos[1], pos[2] + 0.5*(dim-dx))

    actor.SetScale(scale, scale, scale)
    actor.GetProperty().SetColor(color)
    actor.GetProperty().SetOpacity(opacity)

    # The vtkFollower has to be modelled as Actor. Otherwise we could
    # also use PolyData as final render object.
    add(actor)
    return Prop(actor)


def _caption(pos, text, size=2.0, opacity=0.0, color=(1.0, 1.0, 1.0)):
    # This method appears to be unused... remove in future release!
    textActor = vtk.vtkCaptionActor2D()
    textActor.SetAttachmentPoint(pos)
    textActor.SetCaption(text)
    textActor.SetBorder(False)
    textActor.SetThreeDimensionalLeader(True)
    textActor.SetLeader(False)
    textActor.SetPosition(-5.0, -5.0)
    textActor.SetWidth(0.01*size)
    textActor.SetHeight(0.01*size)
    textActor.SetPadding(0)
    # textActor.GetProperty().SetLineWidth(4)

    textProp = textActor.GetCaptionTextProperty()
    textProp.SetBackgroundColor(colors.black)
    textProp.SetBackgroundOpacity(opacity)
    textProp.SetColor(color)

    add(textActor)
    return textActor


def _commands(terminal_only=False):
    """ Toggle splash screen.
    """
    global _renderer, _splash, _help_message

    message = ('\n' +
        '  ----- Viewer commands -----  \n' +
        '   q,e   close window\n' +
        '     r   reset camera\n' +
        '     h   toggle this message\n' +
        '   tab   toggle overlay\n')

    if terminal_only:
        print(message)
        return

    if _help_message is None:
        renderer = _renderer

        if _splash is None:
            _splash = canvas(layer=1, interactive=False)
        else:
            canvas(_splash)

        # Do not use a timeout to automatically remove the help display.
        # This would leave _help_message in an inconsitent state!
        _help_message = display(message, y=0.9, shadow=True)
        _renderer = renderer
    else:
        delete(_help_message)

        _renwin.RemoveRenderer(_splash)
        _splash = None
        _help_message = None


def _show(width=1200, height=600, title=None, position=(0, 0), *, info=False,
         lmbdown=None, lmbup=None, rmbdown=None, rmbup=None, keydown=None,
         keyup=None, mousemove=None):
    """ Start the VTK event loop.

    Open window for rendering and start the VTK event loop.

    Parameters
    ----------
    width : int, optional
        Window width in pixels.
    height : int, optional
        Window height in pixels.
    title : str, optional
        Window title.
    position : 2-tuple (int, int)
        Window position.

    Keyword Arguments
    -----------------
    lmbdown : list[callable]
        Left button press callbacks.
    lmbup : list[callable]
        Left button release callbacks.
    rmbdown : list[callable]
        Right button press callbacks.
    rmbup : list[callable]
        Right button release callbacks.
    keydown : list[callable]
        Key press callbacks.
    keyup : list[callable]
        Key release callbacks.
    mousemove : list[callable]
        Mouse move callbacks.

    Note
    ----
    This is a blocking function, a script will not advance beyond it until
    the event loop stops. Interaction with displayed objects has to be
    triggered by mouse and keyboard events and corresponding event handlers,
    see below.


    .. rubric:: Mouse and keyboard events

    Button press and release events as well as mouse move events are
    recognized. Key press and release events are recognized. Assign a list
    of callbacks to the corresponding keyword argument.

    Note
    ----
    If more than one callback is registered to an event, callbacks are
    executed in the given order.


    .. rubric:: Callback functions

    A callback function's signature has to be defined in the following way:

        .. py:function:: callback(iren, x, y, **kwargs)

           :param iren: Identifies the render window.
           :type iren: vtkRenderWindowInteractor
           :param x: Display coordinates of the mouse cursor.
           :type x: int
           :param y: Display coordinates of the mouse cursor.
           :type y: int


    When activated the callback receives a handle to the affected render
    window via the corresponding render window interactor `iren` as well
    as the mouse cursor position inside this windows in pixels.

    The `iren` argument can also be used to query the status of modifier
    keys via its :meth:`GetShiftKey()`, :meth:`GetAltKey()`, and
    :meth:`GetControlKey()` methods.

    Note
    ----
    An object itself can be used as callback when it implements the
    :meth:`__call__` method.
    """
    # Global state variables that are modified in this function. Should
    # be reset when show() terminates.
    global _renderer, _renwin, _splash

    # This method should only be called once. It can be called again in
    # a script if the active window has been closed.
    if _interactors:
        return

    # Check if a previous window instance has been closed and should now
    # be displayed again.
    if _renwin is not None:
        width, height = _renwin.GetSize()
        title = _renwin.GetWindowName()
        position = _renwin.GetPosition()
    else:
        # Only reset the camera if this is the first time the render
        # window is displayed.
        for renderer in _renderers:
            renderer.ResetCamera() #-10.0, 10.0, -10.0, 10.0, -10.0, 10.0)

    # Create a window, set its size and title. Multisampling is turned
    # off because of transparent objects.
    _renwin = vtk.vtkRenderWindow()
    _renwin.SetPosition(position)
    _renwin.SetSize(width, height)
    _renwin.SetWindowName(str(title))
    _renwin.SetMultiSamples(0)
    _renwin.SetAlphaBitPlanes(1)
    _renwin.SetNumberOfLayers(2)

    if _renderer is None:
        # Create default viewport. The canvas() function adds the new
        # viewport to the renderers of the _renwin render window.
        canvas()

    # Attach renderers to window. Each renderer is responsible for a
    # viewport inside the main render window.
    for renderer in _renderers:
        if not _renwin.HasRenderer(renderer):
            _renwin.AddRenderer(renderer)

    # Set up the render window interactor with its customized trackball
    # interactor style.
    iren = vtk.vtkRenderWindowInteractor()
    iren.SetRenderWindow(_renwin)
    iren.SetInteractorStyle(_MouseInteractorStyle(lmbdown, lmbup,
                                                  rmbdown, rmbup,
                                                  keydown, keyup, mousemove))

    # Add to the list of all render window interactors. If no windows
    # are created by window(), this will be a 1-element list.
    _interactors.append(iren)

    # Calling this method later does not place the axes_widget at the
    # correct spot.
    _renwin.Render()

    # Set application window taskbar and dock icon.
    _app_icon(_renwin)

    # Camera orientation widget was introduced in VTK 9.1, alterantively
    # we can show an axis widget.
    if (vtk.vtkVersion.GetVTKMajorVersion() > 8
            and vtk.vtkVersion.GetVTKMinorVersion() > 0):
        # A reference to the widget has to be maintained to prevent it
        # from being garbage collected immediately.
        iren.axes_widget = vtk.vtkCameraOrientationWidget()
        iren.axes_widget.SetParentRenderer(_renderer)
        iren.axes_widget.GetRepresentation().SetPadding(40, 40)
        iren.axes_widget.SquareResize()
        iren.axes_widget.SetEnabled(True)
    else:
        # Axes display in the lower left corner of each viewport. Only
        # shown in the active viewport, i.e., the one with mouse focus.
        iren.axes_widget = vtk.vtkOrientationMarkerWidget()
        iren.axes_widget.SetOrientationMarker(vtk.vtkAxesActor())
        iren.axes_widget.SetCurrentRenderer(_renderer)
        iren.axes_widget.SetInteractor(iren)
        iren.axes_widget.SetViewport(0.0, 0.0, 0.2, 0.2)
        # iren.axes_widget.SetSizeConstraintDimensionSizes(128, 256)
        # iren.axes_widget.SetShouldConstrainSize(True)
        iren.axes_widget.SetInteractive(False)
        iren.axes_widget.SetEnabled(True)

    # Details about OpenGL support and hardware acceleration. Printed on
    # the overlay viewport.
    if info:
        ren = _renderer

        if _splash is None:
            _splash = canvas(layer=1, interactive=False)
        else:
            canvas(_splash)

        display(f"VTK Version {vtk.vtkVersion.GetVTKVersion()}\n" +
                f"OpenGL support {_renwin.SupportsOpenGL()}\n" +
                f"Hardware acceleration {_renwin.IsDirect()}",
                x=0.8, y=.15, shadow=True)

        _renderer = ren

    # Start the window interactor event loop. Closing the windows stops
    # the loop. Alternatively a more expensive polling loop can be used.
    iren.Start()

    # This is helpful in an interactive sessions in IPython. Also allows
    # us to call show() more than once in a script.
    _interactors.clear()
    # _renderers.clear()

    # _renwin = None
    # _renderer = None
    # _splash = None


def _window(width=1200, height=600, title=None, color=colors.white,
           color2=None, camera=None, interactive=True):
    """ Create render window (experimental).

    Create a secondary window. Secondary windows are limited to a single
    viewport whose properties are set during window creation.

    Parameters
    ----------
    width : int, optional
        Window width in pixels.
    height : int, optional
        Window height in pixels.
    title : str, optional
        Window title.
    color : array_like, shape (3, ), optional
        Window background color.
    color2 : array_like, shape (3, ), optional
        Top background color for gradient background.
    camera : vtkRenderer or vtkCamera, optional
        Useful to sync the view of different renderers.
    interactive : bool, optional
        Toggle event notification for the window's viewport.

    Returns
    -------
    vtkRenderWindow
        The newly created render window.

    Note
    ----
    Using secondary windows can cause segmentation faults depending on the
    used operating system and VTK version. Additionally secondary windows
    have to be closed using the keyboard shortcut 'x' instead of the close
    button.
    """
    # Create viewport that spans the entire render window. Windows created
    # by this function are limited to one renderer. Such renderers do not
    # go to the list _renderers of all renderers.
    ren = vtk.vtkRenderer()
    ren.SetUseDepthPeeling(1)
    ren.SetOcclusionRatio(0.1)
    ren.SetMaximumNumberOfPeels(10)
    ren.SetUseFXAA(1)

    # Apply user defined customization to the look and feel of the window.
    ren.SetBackground(color)
    ren.SetInteractive(interactive)

    if color2 is not None:
        ren.SetBackground2(color2)
        ren.SetGradientBackground(True)

    if camera is not None:
        # Set the provided camera. Either directly or use the camera
        # of another renderer. The latter case will sync the viewports.
        if isinstance(camera, vtk.vtkRenderer):
            camera = camera.GetActiveCamera()

        ren.SetActiveCamera(camera)
    else:
        # Change the camera position. It will still look at the origin
        # of the world coordinate system.
        cam = ren.GetActiveCamera()
        cam.SetPosition(1.0, 1.0, 0.3)
        cam.SetViewUp(0.0, 0.0, 1.0)

    # Create a window, set its size and title. Multisampling is turned
    # off because of transparent objects.
    renwin = vtk.vtkRenderWindow()
    renwin.SetSize(width, height)
    renwin.SetWindowName(str(title))
    renwin.SetMultiSamples(0)
    renwin.SetAlphaBitPlanes(1)
    renwin.AddRenderer(ren)

    # Seems to be too early to call this method. Results in segmentation
    # faults on some VTK implementations.
    # renwin.Render()

    iren = vtk.vtkRenderWindowInteractor()
    iren.SetRenderWindow(renwin)
    iren.SetInteractorStyle(_MouseInteractorStyle())

    # Apparently this should be the last call when creating a new window.
    # iren.Initialize()

    # Add to the list of all interactors. This interactors will never
    # control the main render window.
    _interactors.append(iren)

    # Calling this method later does not place the axes_widget at the
    # correct spot.
    renwin.Render()

    # Set application window taskbar and dock icon.
    _app_icon(renwin)

    # Camera orientation widget was introduced in VTK 9.1, alterantively
    # we can show an axis widget.
    if (vtk.vtkVersion.GetVTKMajorVersion() > 8
            and vtk.vtkVersion.GetVTKMinorVersion() > 0):
        # A reference to the widget has to be maintained to prevent it
        # from being garbage collected immediately.
        iren.axes_widget = vtk.vtkCameraOrientationWidget()
        iren.axes_widget.SetParentRenderer(ren)
        iren.axes_widget.GetRepresentation().SetPadding(40, 40)
        iren.axes_widget.SquareResize()
        iren.axes_widget.SetEnabled(True)
    else:
        # Axes display in the lower left corner of each viewport. Only
        # shown in the active viewport, i.e., the one with mouse focus.
        iren.axes_widget = vtk.vtkOrientationMarkerWidget()
        iren.axes_widget.SetOrientationMarker(vtk.vtkAxesActor())
        iren.axes_widget.SetCurrentRenderer(ren)
        iren.axes_widget.SetInteractor(iren)
        iren.axes_widget.SetViewport(0.0, 0.0, 0.2, 0.2)
        iren.axes_widget.SetSizeConstraintDimensionSizes(128, 256)
        # iren.axes_widget.SetShouldConstrainSize(True)
        iren.axes_widget.SetInteractive(False)
        iren.axes_widget.SetEnabled(True)

    # Initialize the render window interactor. Appears that only one
    # interactor has to be initialized/started?!
    # iren.Initialize()

    return renwin


def _main():
    parser = ArgumentParser()

    parser.add_argument('file', nargs='*', type=str, help='OBJ input file')
    parser.add_argument('--aabb', action='store_true', help='show AABB')
    parser.add_argument('--edges', action='store_true', help='show edges')
    parser.add_argument('--silhouette', action='store_true')

    args = parser.parse_args()
    canvas(top_color=colors.black, hidden_line=True, FXAA=True)

    for file in args.file:
        reader = vtk.vtkOBJReader()
        reader.SetFileName(file)
        reader.Update()

        # Instances of vtkOBJReader produce vtkPolyData instances. This
        # includes normal vector if stored in the file (can be accessed
        # via .GetPointData().GetNormals())
        add(mesh := PolyMesh(reader.GetOutput()))
        mesh.name = Path(file).name
        mesh.pickable = True

        # Only for testing, remove later...
        # height = mesh.points[:, 2]
        # mesh.colorize('verts', height, interpolate_scalars=True)
        # mesh.lookuptable(range=(min(height), max(height)))
        # mesh.contour(height, width=4) #, color='scalars')

        # colorbar(mesh)

        if args.aabb:
            aabb(mesh, labels='both')

        if args.edges:
            mesh.edges(width=1, color=colors.ivory_black)

        # if args.silhouette:
        #     silhouette(mesh, width=4, color=colors.black)

    def capture(iren, *args, **kwargs):
        if iren.GetControlKey() and iren.GetKeySym().lower() == 's':
            screenshot('screenshot.png')

    # Window title holds the name of the first file even if multiple files
    # were given.
    show(title=Path(args.file[0]).name, info=True, lmbdown=[_show_id],
         keydown=[capture])


def _show_id(iren, x, y, **kwargs):
    """
    """
    if iren.GetControlKey():
        # This is meant for meshes. Does not work for pure point clouds
        # since they define no cells.
        actor, point, id, cell_id = pick(x, y, items='cells', iren=iren)

        if actor is not None:
            print(f"picked actor: {BOLD}{actor.GetObjectName()}{ENDC}")
            print(f"\t├─ picked cell with index #{cell_id}")
            print(f"\t├─ pick position in cell {point}")
            print(f"\t└─ closest vertex of cell #{cell_id} " +
                  f"to pick position: #{id}")

            display(f"\n   {actor.GetObjectName()}: cell #{cell_id}, " +
                    f"vert #{id}   \n", x=0.5, y=0.2, size=16,
                    color=colors.white, hjust='center', vjust='center',
                    shadow=True, bold=True, timeout=1500)


class Prop:
    """ Render object.

    Base class for all VTK wrappers.

    Parameters
    ----------
    prop : vtkProp
        Instance of the vtkProp class.
    """

    def __init__(self, prop):
        # Typically prop is an instance object derived from vtkProp like
        # vtkActor or vtkActor2D. Wrapped objects are not pickable by
        # default.
        self._vtk_prop = prop
        self._vtk_prop.SetPickable(False)

        # Render objects may spawn children. Silhouettes and contours are
        # the primary examples.
        self._spawn = []

    @property
    def prop(self):
        """ Wrapped VTK instance.

        Access the wrapped VTK instance object. Exposes all low-level VTK
        functionality of the wrapped object.
        """
        return self._vtk_prop

    @property
    def name(self):
        """ Prop name.

        Set and get name of the prop.
        """
        return self._vtk_prop.GetObjectName()

    @name.setter
    def name(self, value):
        self._vtk_prop.SetObjectName(str(value))

    @property
    def bounds(self):
        """ Axis aligned bounding box.

        A pair ``(min, max)`` of points holding the min and max values along
        each of the three coordinate dimensions.
        """
        # Results in a list of intervals for each space dimension. Get
        # the lower bounds as every second entry starting from 0 and the
        # upper bounds as every second entry starting from 1..
        bounds = self._vtk_prop.GetBounds()
        return np.array(bounds[0::2]), np.array(bounds[1::2])

    @property
    def visible(self):
        """ Object visibility.

        Query and toggle object visibility.
        """
        return self._vtk_prop.GetVisibility()

    @visible.setter
    def visible(self, value):
        self._vtk_prop.SetVisibility(bool(value))

        try:
            for prop in self._spawn:
                prop._vtk_prop.SetVisibility(bool(value))
        except AttributeError:
            pass

    @property
    def pickable(self):
        """ Pickable property.

        Query and toggle whether object geometry can be picked. Objects
        are not pickable by default.
        """
        return self._vtk_prop.GetPickable()

    @pickable.setter
    def pickable(self, value):
        self._vtk_prop.SetPickable(bool(value))


class PropertyMixin:
    # Assumes that self._vtk_prop is derived from a class that provides
    # the GetProperty() method. Apparently this requires self._vtk_prop
    # to be a subclass of vtkActor.

    @property
    def opacity(self):
        """ Object opacity.

        Set and get opacity value between 0.0 (fully transparent) and
        1.0 (fully opaque).
        """
        return self.prop.GetProperty().GetOpacity()

    @opacity.setter
    def opacity(self, value):
        self.prop.GetProperty().SetOpacity(value)

    @property
    def backface_opacity(self):
        """ Backface opacity.

        Set and get backface opacity value.
        """
        if (property := self.prop.GetBackfaceProperty()) is not None:
            return property.GetOpacity()

        return self.opacity

    @backface_opacity.setter
    def backface_opacity(self, value):
        # If no backface property is defined, create a new one and set
        # backface  color to object color.
        if (property := self.prop.GetBackfaceProperty()) is None:
            self.prop.SetBackfaceProperty(property := vtk.vtkProperty())
            property.SetColor(self.color)

        property.SetOpacity(value)

    @property
    def wireframe(self):
        """ Wireframe display.

        Toggle between wireframe and surface (solid) rendering.
        """
        # Taken from vtkProperty.h file: VTK_POINTS 0, VTK_WIREFRAME 1, and
        # VTK_SURFACE 2.
        return self.prop.GetProperty().GetRepresentation() == 1

    @wireframe.setter
    def wireframe(self, value):
        # There is a third representation: SetRepresentationToPoints() which
        # is currently not exposed in the Prop class.
        if value:
            self.prop.GetProperty().SetRepresentationToWireframe()
        else:
            self.prop.GetProperty().SetRepresentationToSurface()

    @property
    def shading(self):
        """ Shading algorithm.

        .. versionadded:: 1.1.0

        Set shading to either 'flat', 'gouraud', or 'phong' interpolation.
        Except for flat shading, all shading algorithms require surface
        normal information.
        """
        return self.prop.GetProperty().GetInterpolationAsString()

    @shading.setter
    def shading(self, value):
        match value.lower():
            case 'flat':
                self.prop.GetProperty().SetInterpolationToFlat()
            case 'gouraud':
                self.prop.GetProperty().SetInterpolationToGouraud()
            case 'phong':
                self.prop.GetProperty().SetInterpolationToPhong()


class MapperMixin:
    # Assumes that self._vtk_prop is derived from a class that provides
    # the GetMapper() method.

    def lookuptable(self, range=None, gradient=None, size=None,
                    logscale=None, **kwargs):
        """ Modify lookup table properties.

        An objects' lookup tables determines how entries of a scalar array
        are translated to color values. Lookup tables have no effect when
        directly mapping RGB color values.

        Parameters
        ----------
        range : (float, float), optional
            Accpeted range of scalar values, defaults to [0, 1].
        gradient : str, optional
            Color scheme identifier. Smooth color gradients are defined
            by the color schemes 'hot', 'cool', 'jet', and 'grey'. Discrete
            color series are defined in the :class:`vtkColorSeries` class.
        size : int, optional
            Size of lookup table.
        logscale : bool, optional
            Switch between linear and logarithmic scale.
        below, above, nan : array_like
            Color for scalars out of range and NaN scalars. Colors can be
            specified vy RGB of RGBA values.
        """
        # The current lookup table. Properties are modified according to the
        # given parameters. None values preserve the corresponding property.
        lut = self._vtk_prop.GetMapper().GetLookupTable()
        _tweak_lut(lut, range, gradient, size, logscale, **kwargs)

    def categorical(self, values, labels=None, colors=None, **kwargs):
        """ Modify lookup table properties.


        """
        lut = self._vtk_prop.GetMapper().GetLookupTable()
        _tweak_categorical_lut(lut, values, labels, colors, **kwargs)


class GlyphMixin:

    def index(self, id):
        """ Glyph index.

        Glyphs and points of the original point set (the `points` argument
        provided at construction time) are in correspondence. This method
        translates between points on the glyphs to points of the underlying
        point set.

        Parameters
        ----------
        id : int
            Point identifier.

        Returns
        -------
        int
            Original point identifier.

        Notes
        -----
        If all glyphs have the same number of points, say k, then the
        index of the original point can be obtained as n div k, where n
        denotes the index of a point on one of the displayed glyphs.
        """
        # The 'InputPointIds' array is added by the SetGeneratePointIds()
        # method of vtkGlyph3D.
        data = self.prop.GetMapper().GetInput().GetPointData()
        inds = data.GetArray('InputPointIds')

        return inds.GetValue(id)

    @property
    def scale(self):
        """ Scale property.

        Set and get global scale factor for all glyphs.
        """
        # Global scale factor that is multiplied by scalars values if
        # used to set per point scale factors.
        return self._vtk_glyph.GetScaleFactor()

    @scale.setter
    def scale(self, value):
        value = np.atleast_1d(value)

        # Should scaling of the other type be impcitly disabled when data
        # of the other type is provided? Currently both scale factors are
        # multiplied.
        if len(value) == 1:
            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleFactor(value[0])
        elif len(value) == self._vtk_polydata.GetNumberOfPoints():
            self._scalars = value

            array = numpy_to_vtk(self._scalars)
            array.SetName(self._name + '_scale')

            self._vtk_polydata.GetPointData().AddArray(array)

            # There is no SetScaleModeToDataScalingOn(), just set the
            # scale mode to scalar or vector to enable it!
            self._vtk_glyph.SetScaleFactor(1.0)
            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleModeToScaleByScalar()
            self._vtk_glyph.SetInputArrayToProcess(
                0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                array.GetName())
        else:
            raise ValueError()

    @property
    def color(self):
        """ Color property.

        Setting the color attribute disables coloring using previously
        set scalars with :meth:`colorize`.
        """
        return self._vtk_prop.GetProperty().GetColor()

    @color.setter
    def color(self, value):
        self._vtk_prop.GetMapper().SetScalarVisibility(False)
        self._vtk_prop.GetProperty().SetColor(value)

    def colorize(self, scalars):
        numpts = self._vtk_polydata.GetNumberOfPoints()
        colors = np.asarray(scalars)

        if colors.shape == (numpts, ) or colors.shape == (numpts, 3):
            self._colors = colors

            colors = numpy_to_vtk(self._colors)
            colors.SetName(self._name + '_color')

            # This will replaces an array of the same name if present. We
            # use field data because point data scalars are already used
            # to scale the glyph!
            self._vtk_polydata.GetPointData().AddArray(colors)

            mapper = self._vtk_prop.GetMapper()
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(colors.GetName())
            mapper.SetScalarVisibility(True)

            # Direct colors if the array has 3 components, otherwise
            # map the scalars through the lookup table.
            if self._colors.ndim  == 1:
                mapper.SetColorModeToMapScalars()
            else:
                mapper.SetColorModeToDirectScalars()
        else:
            raise ValueError()

    def silhouette(self, width=1, style=None, color=colors.black):
        silhouette = vtk.vtkPolyDataSilhouette()
        silhouette.SetInputConnection(self._vtk_glyph.GetOutputPort())
        silhouette.SetCamera(_renderer.GetActiveCamera())
        silhouette.SetEnableFeatureAngle(False)
        silhouette.SetBorderEdges(True)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(silhouette.GetOutputPort())
        mapper.SetResolveCoincidentTopologyToPolygonOffset()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(color)
        actor.GetProperty().SetLineWidth(width)

        if style == 'lines':
            actor.GetProperty().SetRenderLinesAsTubes(False)
        elif style == 'tubes':
            actor.GetProperty().SetRenderLinesAsTubes(True)

        self._spawn.append(prop := Prop(actor))

        add(prop)
        return prop

    def modified(self):
        """ Update notification.

        Should be called when the contents of a shared data buffer are
        modified.

        Notes
        -----
        Changing the **shape** of a shared data buffer is likely to
        result in a segmentation fault or other undefined behavior.
        """
        self._vtk_polydata.GetPoints().Modified()
        self._vtk_polydata.GetPointData().Modified()
        self._vtk_polydata.GetCellData().Modified()
        self._vtk_polydata.Modified()


# class BoxArray(Actor):

#     def __init__(self, boxes):
#         prop = vtk.vtkPropAssembly()

#         for box in boxes:
#             prop.AddPart(self._build(box[0, :], box[1, :]))

#         super().__init__(prop)

#     def _build(self, a, b):
#         cube = vtk.vtkCubeSource()
#         cube.SetBounds(a[0], b[0],
#                        a[1], b[1],
#                        a[2], b[2])
#         cube.Update()

#         mapper = vtk.vtkPolyDataMapper()
#         mapper.SetInputData(cube.GetOutput())

#         actor = vtk.vtkActor()
#         actor.SetMapper(mapper)

#         return actor


class _ConeField():
    """ Family of cones.

    Visual representation of a family of (double) cones. Individual cones
    are defined by their apex, height, and base radius. Either the height
    or radius may be replaced by an angle. Specifiying all three values is
    considered as invalid input.

    Parameters
    ----------
    points : array_like
        Point cloud in 3-space, one point per row. Each point defines
        the apex of a cone.
    vectors : array_like
        Vector field in 3-space, one vector per row. Vectors define
        cone axis directions and don't have to be normalized.
    angle : array_like
        One angle per cone. Angles are measured in radians.
    radius : array_like
        One positive radius per cone.
    height : array_like
        One non-negative height per cone.
    double : bool
        :obj:`True` will generate double cones.
    cap : bool
        :obj:`True` to close the cone along its base.
    resolution : int
        The number of vertices along the base circle.

    Notes
    -----
    One of `angle`, `height`, `radius` has to be explicitly set the
    :obj:`None` during initialization. Note that `angle` refers to half the
    opening angle of a cone.
    """

    def __init__(self, points, vectors, angle, radius, height, double,
                 cap, resolution):
        # Convert to ndarray. The data buffers of the resulting arrays
        # are then shared with VTK. If the arguments are already of type
        # ndarray no data duplication happens.
        self.points = np.asarray(points)
        self.vecpos = np.asarray(vectors)

        # This will be shared by both polydata objects when displaying
        # double cones.
        self._points = vtk.vtkPoints()
        self._points.SetData(numpy_to_vtk(self.points))

        # The index array is also only needed once and shared in case of
        # double cones.
        indices = vtk.vtkIntArray()
        indices.SetNumberOfComponents(1)
        indices.SetName('index')

        for id in range(len(self.points)):
            indices.InsertNextTuple1(id)

        self._indices = indices

        # We define cones from radius and height. If one of those is missing
        # it is computed using the angle value (required in this case).
        if (radius is None
                and (angle is not None and height is not None)):
            angle = np.atleast_1d(angle)
            height = np.atleast_1d(height)
            radius = height * np.tan(angle)
        elif (height is None
                and (angle is not None and radius is not None)):
            angle = np.atleast_1d(angle)
            radius = np.atleast_1d(radius)
            height = radius / np.tan(angle)
        else:
            raise ValueError('wrong number of arguments')

        if double:
            self.vecneg = -self.vecpos

            prop = vtk.vtkPropAssembly()
            prop.AddPart(self._build(self.vecpos, radius, height,
                                     cap, resolution))
            prop.AddPart(self._build(self.vecneg, radius, height,
                                     cap, resolution))
        else:
            prop = self._build(self.vecpos, radius, height, cap, resolution)

        super().__init__(prop)

    def _build(self, axis, radius, height, capping, resolution):
        """ Build glyph representation.
        """
        self._polydata = vtk.vtkPolyData()
        self._polydata.SetPoints(self._points)
        self._polydata.GetPointData().SetVectors(numpy_to_vtk(axis))
        self._polydata.GetPointData().AddArray(self._indices)

        glyph = vtk.vtkGlyph3D()
        glyph.SetInputData(self._polydata)

        # The source shape used for glyphs. If rendering is too slow when
        # there is a large number of glyphs, the resolution can be reduced.
        for id, (h, r) in enumerate(zip(height, radius, strict=True)):
            cone = vtk.vtkConeSource()
            cone.SetResolution(resolution)
            cone.SetCapping(capping)

            # Cone source objects only accepts non-negative values for height
            # and radius, angles have to be in the range [0.0, 90.0]. In all
            # other cases no shape is displayed without any error message.
            cone.SetHeight(h)
            cone.SetRadius(r)
            cone.SetCenter(-0.5 * h, 0.0, 0.0)

            glyph.SetSourceConnection(id, cone.GetOutputPort())

        glyph.SetRange(0, len(self.points) - 1)
        glyph.SetIndexModeToScalar()
        glyph.SetInputArrayToProcess(0, 0, 0, 0, 'index')
        glyph.OrientOn()
        glyph.SetVectorModeToUseVector()
        glyph.ScalingOff()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(glyph.GetOutputPort())
        mapper.SetScalarModeToUsePointFieldData()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        return actor


class _VectorField():

    def __init__(self, data, scale=1.0, color=colors.green_pale,
                 shaft_radius=0.025, tip_radius=0.05, tip_length=0.5,
                 resolution=6):
        # The source shape used for glyphs. Reduce resolution if rendering
        # is too slow when a large number of glyphs is displayed.
        arrow = self.arrow_source(shaft_radius, tip_radius, tip_length,
                                  resolution)

        if isinstance(data, vtk.vtkPolyData):
            self._points = vtk_to_numpy(data.GetPoints().GetData())
            self._vectors = vtk_to_numpy(data.GetPointData().GetNormals())

            self._vtk_polydata = data

            glyph = vtk.vtkGlyph3D()
            glyph.SetInputData(data)
            glyph.SetSourceConnection(arrow.GetOutputPort())
            glyph.OrientOn()
            glyph.SetVectorModeToUseNormal()
            glyph.SetScaleModeToDataScalingOff()
            glyph.SetScaleFactor(scale)

            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(glyph.GetOutputPort())
            mapper.ScalarVisibilityOff()

            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(color)
        else:
            self._points = np.asarray(data[0])
            self._vectors = np.asarray(data[1])

            if not np.all(np.isfinite(self._vectors)):
                raise ValueError('infinite vector coordinate(s)')

            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(self._points))

            scalars = vtk.vtkFloatArray()
            scalars.SetNumberOfComponents(1)
            scalars.SetName('glyph_scale')

            colors = vtk.vtkFloatArray()
            colors.SetNumberOfComponents(3)
            colors.SetName('glyph_color')

            if np.shape(color) == (3, ):
                color_ = iter(lambda: color, None)
            else:
                color_ = iter(color)

            if isinstance(scale, int) or isinstance(scale, float):
                scale_ = iter(lambda: scale, None)
            else:
                scale_ = iter(scale)

            # Starting with Python 3.10 zip supports the 'strict' keyword
            # argument. Helps to check consistency of points and vectors.
            for _ in zip(self._points, self._vectors, strict=True):
                scalars.InsertNextTuple1(next(scale_))
                colors.InsertNextTuple3(*next(color_))

            self._vtk_polydata = vtk.vtkPolyData()
            self._vtk_polydata.SetPoints(points)

            point_data = self._vtk_polydata.GetPointData()
            point_data.SetVectors(numpy_to_vtk(self._vectors))
            point_data.AddArray(scalars)
            point_data.AddArray(colors)
            point_data.SetActiveScalars('glyph_scale')

            glyph = vtk.vtkGlyph3D()
            glyph.SetInputData(self._vtk_polydata)
            glyph.SetSourceConnection(arrow.GetOutputPort())
            glyph.OrientOn()
            glyph.SetVectorModeToUseVector()
            glyph.ScalingOn()
            glyph.SetScaleModeToScaleByScalar()

            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(glyph.GetOutputPort())
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SetColorModeToDirectScalars()
            mapper.ScalarVisibilityOn()
            mapper.SelectColorArray('glyph_color')

            actor = vtk.vtkActor()
            actor.SetMapper(mapper)

        super().__init__(actor)

    @staticmethod
    def arrow_source(shaft_radius, tip_radius, tip_length, resolution):
        """
        """
        arrow = vtk.vtkArrowSource()
        arrow.SetTipRadius(tip_radius)
        arrow.SetTipLength(tip_length)
        arrow.SetTipResolution(resolution)
        arrow.SetShaftRadius(shaft_radius)
        arrow.SetShaftResolution(resolution)

        return arrow

    def modified(self):
        """
        """
        self._vtk_polydata.GetPoints().Modified()
        self._vtk_polydata.GetPointData().Modified()


class VertexGlyph(PropertyMixin, MapperMixin, GlyphMixin, Prop):
    """ Vertex based glyph.
    """

    def __init__(self, polydata, vectors, source, xform, *, name):
        self._points = None
        self._vectors = None
        self._name = str(name)

        self._vtk_glyph = vtk.vtkGlyph3D()
        self._vtk_glyph.SetInputData(polydata)
        self._vtk_glyph.SetGeneratePointIds(True)
        self._vtk_glyph.SetSourceConnection(source.GetOutputPort())

        if xform is not None:
            self._vtk_glyph.SetSourceTransform(xform)

        if vectors is not None:
            self._vectors = np.asarray(vectors)

            array = numpy_to_vtk(self._vectors)
            array.SetName(self._name + '_vector')

            polydata.GetPointData().AddArray(array)

            self._vtk_glyph.OrientOn()
            self._vtk_glyph.SetVectorModeToUseVector()
            self._vtk_glyph.SetInputArrayToProcess(
                1, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                array.GetName())

            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleModeToScaleByVector()
        else:
            self._vtk_glyph.SetScaling(False)

        self._vtk_polydata = polydata

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self._vtk_glyph.GetOutputPort())
        mapper.SetLookupTable(_generic_lut())
        mapper.SetUseLookupTableScalarRange(True)
        mapper.SetScalarVisibility(False)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        super().__init__(actor)

    @classmethod
    def from_points(cls, points, vectors, source, xform, *, name):
        array = np.asarray(points)

        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(array))

        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)

        glyph = cls(polydata, vectors, source, xform, name=name)
        glyph._points = array

        return glyph


class CellGlyph(PropertyMixin, MapperMixin, GlyphMixin, Prop):
    """ Cell based glyph.
    """

    def __init__(self, polydata, vectors, source, xform, *, name):
        self._points = None
        self._vectors = None
        self._name = str(name)

        centers = vtk.vtkCellCenters()
        centers.SetInputData(polydata)

        self._vtk_glyph = vtk.vtkGlyph3D()
        self._vtk_glyph.SetInputConnection(centers.GetOutputPort())
        self._vtk_glyph.SetGeneratePointIds(True)
        self._vtk_glyph.SetSourceConnection(source.GetOutputPort())

        if xform is not None:
            self._vtk_glyph.SetSourceTransform(xform)

        if vectors is not None:
            self._vectors = np.asarray(vectors)

            array = numpy_to_vtk(self._vectors)
            array.SetName(self._name + '_vector')

            polydata.GetCellData().AddArray(array)

            self._vtk_glyph.OrientOn()
            self._vtk_glyph.SetVectorModeToUseVector()
            self._vtk_glyph.SetInputArrayToProcess(
                1, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                array.GetName())

            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleModeToScaleByVector()
        else:
            self._vtk_glyph.SetScaling(False)

        self._vtk_polydata = polydata

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self._vtk_glyph.GetOutputPort())
        mapper.SetLookupTable(_generic_lut())
        mapper.SetUseLookupTableScalarRange(True)
        mapper.SetScalarVisibility(False)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        super().__init__(actor)

    @property
    def scale(self):
        """ Scale property.

        Set and get global scale factor for all glyphs.
        """
        # Global scale factor that is multiplied by scalars values if
        # used to set per point scale factors.
        return self._vtk_glyph.GetScaleFactor()

    @scale.setter
    def scale(self, value):
        value = np.atleast_1d(value)

        # Should scaling of the other type be impcitly disabled when data
        # of the other type is provided? Currently both scale factors are
        # multiplied.
        if len(value) == 1:
            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleFactor(value[0])
        elif len(value) == self._vtk_polydata.GetNumberOfCells():
            self._scalars = value

            array = numpy_to_vtk(self._scalars)
            array.SetName(self._name + '_scale')

            self._vtk_polydata.GetCellData().AddArray(array)

            # There is no SetScaleModeToDataScalingOn(), just set the
            # scale mode to scalar or vector to enable it!
            self._vtk_glyph.SetScaleFactor(1.0)
            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleModeToScaleByScalar()
            self._vtk_glyph.SetInputArrayToProcess(
                0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                array.GetName())
        else:
            raise ValueError()

    def colorize(self, scalars):
        ncells = self._vtk_polydata.GetNumberOfCells()
        colors = np.asarray(scalars)

        if colors.shape == (ncells, ) or colors.shape == (ncells, 3):
            self._colors = colors

            colors = numpy_to_vtk(self._colors)
            colors.SetName(self._name + '_color')

            # This will replaces an array of the same name if present. We
            # use field data because point data scalars are already used
            # to scale the glyph!
            self._vtk_polydata.GetCellData().AddArray(colors)

            mapper = self._vtk_prop.GetMapper()
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(colors.GetName())
            mapper.SetScalarVisibility(True)

            # Direct colors if the array has 3 components, otherwise
            # map the scalars through the lookup table.
            if self._colors.ndim  == 1:
                mapper.SetColorModeToMapScalars()
            else:
                mapper.SetColorModeToDirectScalars()
        else:
            raise ValueError()


class _OrientedGlyphs(PropertyMixin, MapperMixin, GlyphMixin, Prop):
    """ Glyph base class.

    Base class for all simple oriented glyphs. Displays a scaled and
    oriented `source` shape at all point locations.

    Parameters
    ----------
    points : array_like, vtkPolyData, or vtkPolyDataAlgorithm
        Point coordinates can be specified as an array_like data
        representation or as the point set of a polydata instance.
    vectors : array_like, optional
        Orientation defining vectors. Required if `points` is an
        array_like representation of a point set. Can be omitted if
        normals are specified as point data of a polydata instance.
    source
        Glyph source object.
    xform : vtkTransform
        Source transformation.
    name : str, optional
        Name of array attribute.

    Notes
    -----
    If `array_like` parameters are of type :class:`~numpy.ndarray` their
    data buffer is shared with VTK's data objects (use copies to decouple
    storage).
    """

    def __init__(self, points, vectors, source, src_xform, *, name=None):
        if isinstance(points, Prop):
            points = points._vtk_polydata

        self._points = None
        self._vectors = None

        if isinstance(points, vtk.vtkPolyDataAlgorithm):
            self._vectors = np.asarray(vectors)

            self._vtk_glyph = vtk.vtkGlyph3D()
            self._vtk_glyph.SetInputConnection(points.GetOutputPort())
            self._vtk_glyph.SetGeneratePointIds(True)
            self._vtk_glyph.SetSourceConnection(source.GetOutputPort())
            self._vtk_glyph.OrientOn()
            self._vtk_glyph.SetVectorModeToUseVector()
            self._vtk_glyph.SetInputArrayToProcess(
                1, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, str(name))

            # This allows scaling by the global scale factor but does not
            # use local scale factors associated with individual points.
            # self._vtk_glyph.SetScaleModeToDataScalingOff()

            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleModeToScaleByVector()

            if src_xform is not None:
                self._vtk_glyph.SetSourceTransform(src_xform)
        else:
            if isinstance(points, vtk.vtkPolyData):
                self._vtk_polydata = points
                self._vectors = np.asarray(vectors)

                array = numpy_to_vtk(self._vectors)
                array.SetName(str(name))

                # points.GetPointData().SetVectors(numpy_to_vtk(vectors))
                points.GetPointData().AddArray(array)
            else:
                self._points = np.asarray(points)
                self._vectors = np.asarray(vectors)

                points = vtk.vtkPoints()
                points.SetData(numpy_to_vtk(self._points))

                self._vtk_polydata = vtk.vtkPolyData()
                self._vtk_polydata.SetPoints(points)

                array = numpy_to_vtk(self._vectors)
                array.SetName(str(name))

                pointdata = self._vtk_polydata.GetPointData()
                # pointdata.SetVectors(numpy_to_vtk(self._vectors))
                pointdata.AddArray(array)

            # Note: put glyphs on the GPU by using vtkGlyph3DMapper. This
            # requires changes further down the pipeline...
            self._vtk_glyph = vtk.vtkGlyph3D()
            self._vtk_glyph.SetInputData(self._vtk_polydata)
            self._vtk_glyph.SetGeneratePointIds(True)
            self._vtk_glyph.SetSourceConnection(source.GetOutputPort())
            self._vtk_glyph.OrientOn()
            self._vtk_glyph.SetVectorModeToUseVector()
            self._vtk_glyph.SetInputArrayToProcess(
                1, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, str(name))

            # This allows scaling by the global scale factor but does not
            # use local scale factors associated with individual points.
            # self._vtk_glyph.SetScaleModeToDataScalingOff()

            self._vtk_glyph.SetScaling(True)
            self._vtk_glyph.SetScaleModeToScaleByVector()

            if src_xform is not None:
                self._vtk_glyph.SetSourceTransform(src_xform)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self._vtk_glyph.GetOutputPort())
        mapper.SetLookupTable(_generic_lut())
        mapper.SetUseLookupTableScalarRange(True)
        mapper.SetScalarVisibility(False)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        super().__init__(actor)


class _Spheres(PropertyMixin, MapperMixin, GlyphMixin, Prop):

    def __init__(self, points):
        self._points = np.asarray(points)

        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(self._points))

        self._vtk_polydata = vtk.vtkPolyData()
        self._vtk_polydata.SetPoints(points)

        source = self._sphere()

        self._vtk_glyph = vtk.vtkGlyph3D()
        self._vtk_glyph.SetInputData(self._vtk_polydata)
        self._vtk_glyph.SetGeneratePointIds(True)
        self._vtk_glyph.SetSourceConnection(source.GetOutputPort())

        # Enable scaling via the SetScaleFactor() method. Setting this to
        # False will ignore a scale factor set by SetScaleFactor() method.
        # The default scale factor (if not set explicitly) is 1.
        self._vtk_glyph.SetScaling(False)

        # Disable scaling by per point scale factors. Scaling can be by
        # scalar values or vector magnitude. If scaling and data scaling
        # are both active, scale factor are multiplied.
        self._vtk_glyph.SetScaleModeToDataScalingOff()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self._vtk_glyph.GetOutputPort())
        mapper.SetLookupTable(_generic_lut())
        mapper.SetScalarVisibility(False)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        super().__init__(actor)

    @staticmethod
    def _sphere(resolution=16):
        sphere = vtk.vtkSphereSource()

        sphere.SetCenter(0.0, 0.0, 0.0)
        sphere.SetRadius(1.0)
        sphere.SetPhiResolution(resolution)
        sphere.SetThetaResolution(resolution)

        return sphere

    @staticmethod
    def _cube():
        return vtk.vtkCubeSource()

    # @property
    # def style(self):
    #     if isinstance(self._source, vtk.vtkCubeSource):
    #         return 'cubes'
    #     elif isinstance(self._source, vtk.vtkSphereSource):
    #         return 'spheres'

    #     return 'undefined'

    # @style.setter
    # def style(self, value):
    #     if value == 'cubes':
    #         self._source = self._cube()
    #     elif value == 'spheres':
    #         self._source = self._sphere()

    #     self._vtk_glyph.SetSourceConnection(self._source.GetOutputPort())


class _Arrows(_OrientedGlyphs):
    """ Arrow shaped glyph.
    """

    def __init__(self, points, vectors, shaft_radius=0.025, tip_radius=0.05,
                 tip_length=0.5, resolution=6, *, name=None):
        source = self._arrow(shaft_radius, tip_radius, tip_length, resolution)
        super().__init__(points, vectors, *source, name=name)

    @staticmethod
    def _arrow(shaft_radius=0.025, tip_radius=0.05, tip_length=0.5,
               resolution=6):
        arrow = vtk.vtkArrowSource()

        arrow.SetTipRadius(tip_radius)
        arrow.SetTipLength(tip_length)
        arrow.SetTipResolution(resolution)

        arrow.SetShaftRadius(shaft_radius)
        arrow.SetShaftResolution(resolution)

        return arrow, None


def _arrow_src(shaft_radius=0.025, tip_radius=0.05, tip_length=0.5,
               resolution=10):
    arrow = vtk.vtkArrowSource()

    arrow.SetTipRadius(tip_radius)
    arrow.SetTipLength(tip_length)
    arrow.SetTipResolution(resolution)

    arrow.SetShaftRadius(shaft_radius)
    arrow.SetShaftResolution(resolution)

    return arrow, None


def _arc_src():
    arc = vtk.vtkArcSource()

    arc.SetCenter(0.0, 0.0, 0.0)
    arc.SetNormal(1.0, 0.0, 0.0)
    arc.SetPolarVector(0.0, 1.0, 0.0)
    arc.SetAngle(360.0)
    arc.SetUseNormalAndAngle(True)
    arc.SetResolution(resolution)

    return arc, None


def _cube_src():
    return vtk.vtkCubeSource(), None


def _disk_src(inner=0.0, outer=1.0, resolution=36):
    disk = vtk.vtkDiskSource()

    disk.SetInnerRadius(inner)
    disk.SetOuterRadius(outer)
    disk.SetCircumferentialResolution(resolution)

    xform = vtk.vtkTransform()
    xform.Identity()
    xform.RotateY(90.0)

    return disk, xform


def _sphere_src(center=(0.0, 0.0, 0.0), radius=1.0, meridians=10, circles=10,
                normals=True):
    sphere = vtk.vtkSphereSource()

    sphere.SetCenter(center)
    sphere.SetRadius(radius)
    sphere.SetThetaResolution(meridians)
    sphere.SetPhiResolution(circles)
    sphere.SetGenerateNormals(normals)

    return sphere, None


class _Circles(_OrientedGlyphs):

    def __init__(self, points, vectors, radius):
        super().__init__(points, vectors, *self._arc())

        self.scale(radius)

    @staticmethod
    def _arc(resolution=60):
        arc = vtk.vtkArcSource()

        arc.SetCenter(0.0, 0.0, 0.0)
        arc.SetNormal(1.0, 0.0, 0.0)
        arc.SetPolarVector(0.0, 1.0, 0.0)
        arc.SetAngle(360.0)
        arc.SetUseNormalAndAngle(True)
        arc.SetResolution(resolution)

        return arc, None

    @property
    def width(self):
        return self._vtk_prop.GetProperty().GetLineWidth()

    @width.setter
    def width(self, value):
        self._vtk_prop.GetProperty().SetLineWidth(value)

    @property
    def radius(self):
        return self._scalars

    @radius.setter
    def radius(self, value):
        self.scale(value)

    @property
    def style(self):
        if self._vtk_prop.GetProperty().GetRenderLinesAsTubes():
            return 'tubes'

        return 'lines'

    @style.setter
    def style(self, value):
        if value == 'tubes':
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(True)
        else:
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(False)


class _Cones(Prop, PropertyMixin):

    def __init__(self, points, vectors, angle, radius, height, double,
                 cap, resolution):

        self._points = np.asarray(points)
        self._vectors = np.asarray(vectors)

        self._vtk_points = vtk.vtkPoints()
        self._vtk_points.SetData(numpy_to_vtk(self._points))

        self._vtk_polydata = vtk.vtkPolyData()
        self._vtk_polydata.SetPoints(self._vtk_points)

        pointdata = self._vtk_polydata.GetPointData()
        pointdata.SetVectors(numpy_to_vtk(self._vectors))

        indices = vtk.vtkIntArray()
        indices.SetNumberOfComponents(1)
        indices.SetName('index')

        for id in range(len(self._points)):
            indices.InsertNextTuple1(id)

        self._vtk_polydata.GetPointData().AddArray(indices)

        # colors = vtk.vtkFloatArray()
        # colors.SetNumberOfComponents(3)
        # colors.SetName('color')

        # # for id in range(len(self._points)):
        # #     colors.InsertNextTuple1(id * 0.5)

        # colors.InsertNextTuple3(1.0, 0.0, 0.0)
        # colors.InsertNextTuple3(0.0, 1.0, 0.0)
        # colors.InsertNextTuple3(0.0, 0.0, 1.0)

        # self._vtk_polydata.GetPointData().AddArray(colors)

        if (radius is None
                and (angle is not None and height is not None)):
            angle = np.atleast_1d(angle)
            height = np.atleast_1d(height)
            radius = height * np.tan(angle)
        elif (height is None
                and (angle is not None and radius is not None)):
            angle = np.atleast_1d(angle)
            radius = np.atleast_1d(radius)
            height = radius / np.tan(angle)

        prop = vtk.vtkPropAssembly()
        prop.AddPart(self._cones(height, radius, False, cap, resolution))

        if double:
            prop.AddPart(self._cones(height, radius, True, cap, resolution))

        super().__init__(prop)

    @property
    def actor(self):
        """ Actor instance.

        Actor associated to the first part of the assembly.

        :type: vtkActor
        """
        parts = self._vtk_prop.GetParts()
        parts.InitTraversal()

        return parts.GetNextProp()

    @property
    def color(self):
        """ Color property.

        Setting the global color attribute disables coloring using previously
        set scalars with :meth:`colorize`.

        :type: array_like, shape (3, )
        """
        return self._vtk_prop.GetProperty().GetColor()

    @color.setter
    def color(self, value):
        for actor in self._vtk_prop.GetParts():
            actor.GetProperty().SetColor(value)
            actor.GetMapper().SetScalarVisibility(False)

    def colorize(self, scalars):
        numpts = self._vtk_polydata.GetNumberOfPoints()
        shape = np.shape(scalars)

        if shape == (numpts, ) or shape == (numpts, 3):
            self._colors = np.asarray(scalars)

            colors = numpy_to_vtk(self._colors)
            colors.SetName('color')

            # This will replaces an array of the same name if present.
            self._vtk_polydata.GetPointData().AddArray(colors)

            for actor in self._vtk_prop.GetParts():
                mapper = actor.GetMapper()
                mapper.SetScalarVisibility(True)

                # Direct colors is the array has 3 components, otherwise
                # map the scalars through the lookup table.
                if shape == (numpts, ):
                    mapper.SetColorModeToMapScalars()
                else:
                    mapper.SetColorModeToDirectScalars()

    def lookuptable(self, range=None, gradient=None, logscale=None,
                    size=None, **kwargs):
        """ Modify lookup table properties.

        An objects lookup tables determines how entries of the scalar array
        are translated to color values. Lookup tables have no effect when
        directly mapping RGB color values.

        Parameters
        ----------
        range : (float, float)
            Accpeted range of scalar values.
        gradient : str
            Color scheme identifier, see below.
        logscale : bool
            Switch between linear and logarithmic scale.
        size : int
            Size of lookup table.
        above, below : array_like, shape (4, ), optional
            Color for scalars above/below the specified range.
        nan : array_like, shape (4, ), optional
            Special color for NaN scalar values.


        Smooth color gradients are defined by the color scheme identifiers
        'hot', 'cool', 'jet', and 'grey'. The color schemes 'spectral',
        'diverging', 'blue', 'orange', and 'purple' define a discrete color
        series.

        If provied, out of range values are marked with the `below`,
        `above`, and `nan` colors. Not that those colors also have an alpha
        intensity value to control opacity.

        Notes
        -----
        Arguments not provided have no affect on the corresponding lookup
        table property.
        """
        for actor in self._vtk_prop.GetParts():
            lut = actor.GetMapper().GetLookupTable()
            _tweak_lut(lut, range, gradient, size, logscale, **kwargs)

    @staticmethod
    def _cone(height, radius, capping=False, resolution=24):
        cone = vtk.vtkConeSource()

        cone.SetHeight(height)
        cone.SetRadius(radius)
        cone.SetCenter(-0.5 * height, 0.0, 0.0)

        cone.SetResolution(resolution)
        cone.SetCapping(capping)

        return cone

    def _cones(self, height, radius, flip, capping, resolution):
        glyph = vtk.vtkGlyph3D()
        glyph.SetInputData(self._vtk_polydata)

        for i, (h, r) in enumerate(zip(height, radius, strict=True)):
            cone = self._cone(h, r, capping, resolution)
            glyph.SetSourceConnection(i, cone.GetOutputPort())

        if flip:
            xform = vtk.vtkTransform()
            xform.Identity()
            xform.RotateY(180.0)

            glyph.SetSourceTransform(xform)

        glyph.SetRange(0, len(self._points) - 1)
        glyph.SetIndexModeToScalar()
        glyph.SetInputArrayToProcess(0, 0, 0, 0, 'index')

        glyph.SetColorModeToColorByScalar()
        glyph.SetInputArrayToProcess(3, 0, 0, 0, 'color')

        glyph.ScalingOff()

        glyph.OrientOn()
        glyph.SetVectorModeToUseVector()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(glyph.GetOutputPort())
        mapper.SetLookupTable(_generic_lut())
        mapper.SetUseLookupTableScalarRange(True)
        mapper.SetScalarVisibility(False)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        return actor


class _Disks(_OrientedGlyphs):

    def __init__(self, points, vectors):
        source = self._disk()
        super().__init__(points, vectors, *source)

    @staticmethod
    def _disk(resolution=36):
        disk = vtk.vtkDiskSource()

        disk.SetInnerRadius(0.0)
        disk.SetOuterRadius(1.0)
        disk.SetCircumferentialResolution(resolution)

        xform = vtk.vtkTransform()
        xform.Identity()
        xform.RotateY(90.0)

        return disk, xform


class __VectorField():

    def __init__(self, points, vectors, scale=1.0, color=(0.5, 0.5, 0.5),
                 shaft_radius=0.025, tip_radius=0.05, tip_length=0.5,
                 resolution=6):
        # Prepare the data buffers used by VTK and fill them with the data
        # provided.
        self._points = vtk.vtkPoints()
        self._points.SetData(numpy_to_vtk(points))

        scalars = vtk.vtkFloatArray()
        scalars.SetNumberOfComponents(1)
        scalars.SetName('glyph_scale')

        colors = vtk.vtkFloatArray()
        colors.SetNumberOfComponents(3)
        colors.SetName('glyph_color')

        if np.shape(color) == (3, ):
            color_ = iter(lambda: color, None)
        else:
            color_ = iter(color)

        if isinstance(scale, int) or isinstance(scale, float):
            scale_ = iter(lambda: scale, None)
        else:
            scale_ = iter(scale)

        # Starting with Python 3.10 zip supports the 'strict' keyword argument.
        # Helps to check consistency of points and vectors argument.
        for _, vec in zip(points, vectors, strict=True):
            if np.all(np.isfinite(vec)):
                scalars.InsertNextTuple1(next(scale_))
                colors.InsertNextTuple3(*next(color_))

        self._polydata = vtk.vtkPolyData()
        self._polydata.SetPoints(self._points)
        self._polydata.GetPointData().SetVectors(numpy_to_vtk(vectors))
        self._polydata.GetPointData().AddArray(scalars)
        self._polydata.GetPointData().AddArray(colors)
        self._polydata.GetPointData().SetActiveScalars('glyph_scale')

        # The source shape used for glyphs. If rendering is too slow when there
        # is a large number of glyphs, the resolution of each can be reduced.
        arrow = vtk.vtkArrowSource()
        arrow.SetTipRadius(tip_radius)
        arrow.SetTipLength(tip_length)
        arrow.SetTipResolution(resolution)
        arrow.SetShaftRadius(shaft_radius)
        arrow.SetShaftResolution(resolution)

        glyph = vtk.vtkGlyph3D()
        glyph.SetInputData(self._polydata)
        glyph.SetSourceConnection(arrow.GetOutputPort())
        glyph.OrientOn()
        glyph.SetVectorModeToUseVector()
        glyph.ScalingOn()
        glyph.SetScaleModeToScaleByScalar()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(glyph.GetOutputPort())
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        mapper.SelectColorArray('glyph_color')

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        super().__init__(actor)

    def modified(self):
        self._polydata.GetPoints().Modified()
        self._polydata.GetPointData().Modified()


class PolyData(PropertyMixin, MapperMixin, Prop):
    """ Polygonal shape wrapper.

    Manages most of the visual properties of a polygonal shape. Polygonal
    shapes are modeled upon a point set. If none of the keyword arguments
    are specified the created object represents this point set as a point
    cloud.

    Parameters
    ----------
    points : array_like or vtkPolyData
        Point data. If this is an array_like representation of a point
        set, it is converted to an equivalent :class:`~numpy.ndarray`
        instance.
    verts : list, optional
        Combinatorial vertex definitions.
    lines : list, optional
        Combinatorial line definitions.
    polys : list, optional
        Combinatorial face definitions.

    Notes
    -----
    The `verts`, `lines`, and `polys` arguments are ignored when `data` is
    a :class:`vtkPolyData` instance.
    """

    def __init__(self, points, *, verts=None, lines=None, polys=None):
        if isinstance(points, vtk.vtkPolyData):
            self._points = vtk_to_numpy(points.GetPoints().GetData())
            self._vtk_polydata = points
        else:
            self._points = np.asarray(points)
            self._vtk_polydata = vtk.vtkPolyData()

            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(self._points))

            polydata = self._vtk_polydata
            polydata.SetPoints(points)

            if verts is not None:
                cells = vtk.vtkCellArray()
                for v in verts:
                    cells.InsertNextCell(1, [int(v)])
                polydata.SetVerts(cells)

            if lines is not None:
                cells = vtk.vtkCellArray()
                for e in lines:
                    edge = vtk.vtkIdList()
                    for v in e:
                        edge.InsertNextId(int(v))
                    cells.InsertNextCell(edge)
                polydata.SetLines(cells)

            if polys is not None:
                cells = vtk.vtkCellArray()
                for f in polys:
                    face = vtk.vtkIdList()
                    for v in f:
                        face.InsertNextId(int(v))
                    cells.InsertNextCell(face)
                polydata.SetPolys(cells)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(self._vtk_polydata)
        # mapper.SetResolveCoincidentTopologyToPolygonOffset()

        # Create standard lookup table and how this table is used by
        # the mapper.
        mapper.SetLookupTable(_generic_lut())
        mapper.SetUseLookupTableScalarRange(True)
        mapper.SetScalarVisibility(False)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        # Initialize Prop base class. Mixins don't have an initializer.
        super().__init__(actor)

        # Initialize private properties.
        # self._draggable = None
        # self._scalars = None

    @property
    def points(self):
        """ Point coordinate array access.

        The contents of this array may be changed in place. Calling
        :meth:`modified` will update the visual representation on the next
        render pass.
        """
        return self._points

    @property
    def color(self):
        """ Object color.

        Setting the global color attribute disables coloring using previously
        set scalars with :meth:`colorize`.
        """
        return self.prop.GetProperty().GetColor()

    @color.setter
    def color(self, value):
        self.prop.GetMapper().SetScalarVisibility(False)
        self.prop.GetProperty().SetColor(value)

    @property
    def backface_color(self):
        """ Backface color.
        """
        if (property := self.prop.GetBackfaceProperty()) is not None:
            return property.GetColor()

        return self.color

    @backface_color.setter
    def backface_color(self, value):
        if (property := self.prop.GetBackfaceProperty()) is None:
            self.prop.SetBackfaceProperty(property := vtk.vtkProperty())
            property.SetOpacity(self.opacity)

        property.SetColor(value)

    def labels(self, items, size=14, color=colors.white, *, renderer=None,
               tolerance=0.0001):
        """ Data item labels.

        .. versionadded:: 1.1.0

        Display labels at the vertices or cell centers of an object. This
        is costly when many items are visible!

        Parameters
        ----------
        items : {'verts', 'cells'}
            Data items to label.
        size : int, optional
            Font size of data labels.
        color : array_like, optional
            RGB color of data labels.
        renderer : vtkRenderer, optional
            Renderer instance.
        tolerance : float, optional
            Tolerance value used the determine occlusion.

        Returns
        -------
        Prop
            Corresponding wrapper instance.
        """
        # Not using the visible points filter will display all labels. But
        # using this filter without generating ids will not consistently
        # label the data since hidden points are not assigned labels at all!
        ids = vtk.vtkGenerateIds()
        ids.SetInputData(self._vtk_polydata)

        # Enable generation of point and cell ids. Store the result as field
        # data. Update() will create the actual ids.
        ids.SetPointIds(True)
        ids.SetCellIds(True)
        ids.SetFieldData(True)
        ids.Update()

        # Use the current renderer by default if no renderer is specified.
        renderer = renderer or _renderer

        if items == 'verts':
            select = vtk.vtkSelectVisiblePoints()
            select.SetRenderer(renderer)
            select.SetInputData(ids.GetOutput())
            select.SetTolerance(tolerance)

            # select.SetSelection(500, 700, 200, 400)
            # select.SetSelectionWindow(True)

            mapper = vtk.vtkLabeledDataMapper()
            mapper.SetInputConnection(select.GetOutputPort())
            mapper.GetLabelTextProperty().SetFontSize(size)
            mapper.GetLabelTextProperty().SetColor(color)
            mapper.SetFieldDataName(ids.GetPointIdsArrayName())
            mapper.SetLabelModeToLabelFieldData()

            actor = vtk.vtkActor2D()
            actor.SetMapper(mapper)

            add(actor)
            return Prop(actor)

        if items == 'cells':
            # First create cell (bary)centers. Using the commented Update()
            # and SetInputData() instead of SetInputConnection(), centers
            # remain static and don't move when the underlying data changes.
            centers = vtk.vtkCellCenters()
            centers.SetInputData(ids.GetOutput())
            # centers.Update()

            select = vtk.vtkSelectVisiblePoints()
            select.SetRenderer(renderer)
            # select.SetInputData(centers.GetOutput())
            select.SetInputConnection(centers.GetOutputPort())
            select.SetTolerance(tolerance)

            mapper = vtk.vtkLabeledDataMapper()
            mapper.SetInputConnection(select.GetOutputPort())
            mapper.GetLabelTextProperty().SetFontSize(size)
            mapper.GetLabelTextProperty().SetColor(color)
            mapper.SetFieldDataName(ids.GetCellIdsArrayName())
            mapper.SetLabelModeToLabelFieldData()

            actor = vtk.vtkActor2D()
            actor.SetMapper(mapper)

            add(actor)
            return Prop(actor)

    def colorize(self, items, scalars, interpolate_scalars=False, order='C'):
        r""" Colorize polygonal data.

        Colorize by assinging vertex colors or face colors. Vertex colors
        are interpolated across faces. Colors can be specified directly as
        RGB intensity triples or by mapping scalar values to colors.

        Parameters
        ----------
        items : {'verts', 'cells'}
            Apply color to either vertices or faces.
        scalars : array_like
            Scalar values or RGB color intensities.
        interpolate_scalars : bool, optional
            By default, values obtained from the lookup table are blended
            across a triangle. Set to :obj:`True` to interpolate scalars
            before lookup table access. Only applies when scalars are
            assigned to vertices.
        order : str, optional
            Flattening order when `scalars` is multi-dimensional. Currently
            not used.

        See Also
        --------
        lookuptable : ordinal lookuptable
        categorical : categorical lookuptable

        Notes
        -----
        Use the :func:`colorbar` function to display a visual representation
        of the lookup table used for color mapping.

        Examples
        --------
        Apply colors to the vertices of the unit cube :math:`[0, 1]^3`.
        Since vertex coordinates range between 0 and 1 we use them directly
        as RGB color specification.

        .. code-block:: python

           import m3sh.vis as vis

           box = vis.box([0., 0., 0.], [1., 1., 1.])
           box.edges()
           box.colorize(box.points, 'verts')

           vis.show()


        Color the cube by :math:`z`-coordinate value. Note the difference
        when interpolating scalars before mapping them to colors.

        .. code-block:: python

           import m3sh.vis as vis

           box = vis.box([0., 0., 0.], [1., 1., 1.])
           box.edges()
           box.colorize(box.points[:, 2], 'verts', interpolate_scalars=True)

           vis.colorbar(box)
           vis.show()


        To map colors to faces we have to specify a scalar for each of the
        six faces of the cube. Note that the `interpolate_scalars` argument
        has no effect when mapping colors to faces.

        .. code-block:: python

           import m3sh.vis as vis

           box = vis.box([0., 0., 0.], [1., 1., 1.])
           box.edges()
           box.colorize([.0, .2, .4, .6, .8, 1.], 'cells')

           vis.colorbar(box)
           vis.show()
        """
        # scalars = scalars.reshape(-1, order=order)
        scalars = np.asarray(scalars)

        if items == 'verts':
            self._set_point_scalars(scalars)
        elif items == 'cells':
            self._set_cell_scalars(scalars)
        else:
            raise ValueError(f"invalid items argument '{items}'")

        self.prop.GetMapper().SetInterpolateScalarsBeforeMapping(
            interpolate_scalars)

    # def contour(self, scalars=None, *, levels=None, range=(None, None),
    #             width=None, style=None, color=None):
    #     """
    #     """
    #     if scalars is None and self._scalars is None:
    #         raise ValueError("required argument 'scalars' is missing")

    #     if scalars is not None:
    #         self._set_point_scalars(scalars)

    #     if not hasattr(self, '_contour'):
    #         self._contour = None

    #     if style == '':
    #         delete(self._contour)
    #         self._contour = None
    #         return

    #     if self._contour is None:
    #         lo = self._scalars.min() if range[0] is None else range[0]
    #         hi = self._scalars.max() if range[1] is None else range[1]

    #         curves = vtk.vtkContourFilter()
    #         curves.SetInputData(self._vtk_polydata)
    #         curves.GenerateValues(levels, lo, hi)

    #         mapper = vtk.vtkPolyDataMapper()
    #         mapper.SetInputConnection(curves.GetOutputPort())

    #         actor = vtk.vtkActor()
    #         actor.SetMapper(mapper)
    #         actor.SetPickable(False)

    #         add(actor)
    #         self._contour = actor
    #     else:
    #         actor = self._contour

    #     if width is not None:
    #         actor.GetProperty().SetLineWidth(width)

    #     if style == 'lines':
    #         actor.GetProperty().SetRenderLinesAsTubes(False)
    #     elif style == 'tubes':
    #         actor.GetProperty().SetRenderLinesAsTubes(True)

    #     if color == 'scalars':
    #         mapper.SetColorModeToMapScalars()
    #         mapper.SetLookupTable(self.mapper.GetLookupTable())
    #         mapper.SetUseLookupTableScalarRange(True)
    #         mapper.SetScalarVisibility(True)
    #     elif color is not None:
    #         mapper.SetScalarVisibility(False)
    #         actor.GetProperty().SetColor(color)

    # def verts(self, style=None, size=None, color=None):
    #     """ Vertex display.

    #     Set visual properties of vertices.

    #     Parameters
    #     ----------
    #     style : str, optional
    #         Either 'points' or 'spheres', :obj:`False` to disable.
    #     size : int, optional
    #         Size in pixels.
    #     color : array_like, shape (3, ), optional
    #         Vertex color.

    #     Note
    #     ----
    #     Parameters with a :obj:`None` value do not affect the corresponding
    #     vertex display property.

    #     Important
    #     ---------
    #     On some rendering backends vertex display only works when edges
    #     are displayed. For now use :func:`scatter` as a work-around.
    #     """
    #     if style == 'points':
    #         self._vtk_prop.GetProperty().SetRenderPointsAsSpheres(False)
    #         self._vtk_prop.GetProperty().SetVertexVisibility(True)
    #     elif style == 'spheres':
    #         self._vtk_prop.GetProperty().SetRenderPointsAsSpheres(True)
    #         self._vtk_prop.GetProperty().SetVertexVisibility(True)
    #     elif style == '' or style is False:
    #         self._vtk_prop.GetProperty().SetVertexVisibility(False)
    #     else:
    #         self._vtk_prop.GetProperty().SetVertexVisibility(True)

    #     if size is not None:
    #         self._vtk_prop.GetProperty().SetPointSize(size)

    #     if color is not None:
    #         self._vtk_prop.GetProperty().SetVertexColor(color)

    # def edges(self, style=None, width=None, color=None):
    #     """ Edge display.

    #     Set visual properties of edges.

    #     Parameters
    #     ----------
    #     style : str, optional
    #         Either 'lines' or 'tubes', :obj:`False` to disable.
    #     width : int, optional
    #         Edge width in pixels.
    #     color : array_like, shape (3, ), optional
    #         Edge color.

    #     Note
    #     ----
    #     Parameters with a :obj:`None` value do not affect the corresponding
    #     edge display property.
    #     """
    #     if style == 'lines':
    #         self._vtk_prop.GetProperty().SetRenderLinesAsTubes(False)
    #         self._vtk_prop.GetProperty().SetEdgeVisibility(True)
    #     elif style == 'tubes':
    #         self._vtk_prop.GetProperty().SetRenderLinesAsTubes(True)
    #         self._vtk_prop.GetProperty().SetEdgeVisibility(True)
    #     elif style == '' or style is False:
    #         self._vtk_prop.GetProperty().SetEdgeVisibility(False)
    #     else:
    #         self._vtk_prop.GetProperty().SetEdgeVisibility(True)

    #     if width is not None:
    #         self._vtk_prop.GetProperty().SetLineWidth(width)

    #     if color is not None:
    #         self._vtk_prop.GetProperty().SetEdgeColor(color)

    def silhouette(self, width=1, style=None, color=colors.black):
        silhouette = vtk.vtkPolyDataSilhouette()
        silhouette.SetInputData(self._vtk_polydata)
        silhouette.SetCamera(_renderer.GetActiveCamera())
        silhouette.SetEnableFeatureAngle(False)
        silhouette.SetBorderEdges(True)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(silhouette.GetOutputPort())
        mapper.SetResolveCoincidentTopologyToPolygonOffset()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(color)
        actor.GetProperty().SetLineWidth(width)

        if style == 'lines':
            actor.GetProperty().SetRenderLinesAsTubes(False)
        elif style == 'tubes':
            actor.GetProperty().SetRenderLinesAsTubes(True)

        self._spawn.append(prop := Prop(actor))

        add(prop)
        return prop

    def modified(self):
        """ Update notification.

        Should be called when the contents of a shared data buffer are
        modified.

        Notes
        -----
        Changing the **shape** of a shared data buffer is likely to result
        in segmentation faults or other undefined behavior.
        """
        self._vtk_polydata.GetPoints().Modified()
        self._vtk_polydata.GetPointData().Modified()
        self._vtk_polydata.GetCellData().Modified()
        self._vtk_polydata.Modified()

    def _set_point_scalars(self, value, visible=True):
        polydata = self._vtk_polydata
        polydata.GetCellData().SetScalars(None)

        self._set_scalars(polydata.GetPointData(),
                          polydata.GetNumberOfPoints(), value, visible)

        if visible:
            self._vtk_prop.GetMapper().SetScalarModeToUsePointData()

    def _set_cell_scalars(self, value, visible=True):
        polydata = self._vtk_polydata
        polydata.GetPointData().SetScalars(None)

        self._set_scalars(polydata.GetCellData(),
                          polydata.GetNumberOfCells(), value, visible)

        if visible:
            self._vtk_prop.GetMapper().SetScalarModeToUseCellData()

    def _set_scalars(self, data, size, value, visible):
        mapper = self.prop.GetMapper()

        if value.shape == (size,):
            self._scalars = value
            data.SetScalars(numpy_to_vtk(value))

            if visible:
                mapper.SetColorModeToMapScalars()
                mapper.SetScalarVisibility(True)
        elif value.shape == (size, 3):
            self._scalars = value
            data.SetScalars(numpy_to_vtk(value))

            if visible:
                mapper.SetColorModeToDirectScalars()
                mapper.SetScalarVisibility(True)
        else:
            raise ValueError(f"wrong size of scalar array, {value.shape}")

    # def _reset_scalars(self):
    #     polydata = self._prop.GetMapper().GetInput()

    #     data = polydata.GetPointData()
    #     data.SetScalars(None)
    #     data.Modified()

    #     data = polydata.GetCellData()
    #     data.SetScalars(None)
    #     data.Modified()

    #     self._prop.GetMapper().SetScalarVisibility(False)
    #     self._scalars = None


class __PolyData():
    """ Polygonal shape wrapper.

    Manages visual properties of a polygonal shape. Point clouds are
    polygonal shapes that only define 0-dimensional cells. If `data`
    is an `array_like` representation of a point set, it is converted
    to an equivalent :class:`~numpy.ndarray` instance. The created
    array is then accessible via the :attr:`points` attribute.

    Parameters
    ----------
    data : array_like or vtkPolyData
        Point data.
    verts : list, optional
        Combinatorial vertex definitions.
    lines : list, optional
        Not supported yet.
    faces : list, optional
        Combinatorial face definitions.
    """

    def __init__(self, data, *, verts=None, lines=None, faces=None):
        if isinstance(data, vtk.vtkPolyData):
            self._points = vtk_to_numpy(data.GetPoints().GetData())
            self._polydata = data
        else:
            self._points = np.asarray(data)
            self._polydata = vtk.vtkPolyData()

            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(self._points))

            polydata = self._polydata
            polydata.SetPoints(points)

            if verts is not None:
                cells = vtk.vtkCellArray()
                for v in verts:
                    cells.InsertNextCell(1, [int(v)])
                polydata.SetVerts(cells)

            # if lines is not None:
            #     cells = vtk.vtkCellArray()

            #     for i in range(len(edges) - 1):
            #         if lines[i] > -1 and lines[i+1] > -1:
            #             line = vtk.vtkIdList()
            #             line.InsertNextId(lines[i])
            #             line.InsertNextId(lines[i+1])
            #             cells.InsertNextCell(line)

            #     polydata.SetLines(cells)

            if faces is not None:
                cells = vtk.vtkCellArray()
                for f in faces:
                    face = vtk.vtkIdList()
                    for v in f:
                        face.InsertNextId(int(v))
                    cells.InsertNextCell(face)
                polydata.SetPolys(cells)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(self._polydata)

        # Create standard lookup table and how this table is used
        # by the mapper.
        mapper.SetLookupTable(_generic_lut())
        mapper.SetUseLookupTableScalarRange(True)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        # Initialize base class.
        super().__init__(actor)

        # Initialize private properties.
        self._draggable = None
        self._scalars = None

    @property
    def points(self):
        """ Point coordinate array access.

        The contents of this array may be changed in place. Calling
        :meth:`modified` will update the visual representation on the
        next render pass.
        """
        return self._points

    @property
    def polydata(self):
        """ Data access.

        Access VTK's polygonal shape definition.
        """
        return self._polydata
        # return self._prop.GetMapper().GetInput()

    @property
    def color(self):
        """ Color property.

        Setting the global color attribute disables coloring using previously
        set scalars with :meth:`colorize`.
        """
        return self._prop.GetProperty().GetColor()

    @color.setter
    def color(self, value):
        self._prop.GetMapper().SetScalarVisibility(False)
        self._prop.GetProperty().SetColor(value)

    @property
    def scalars(self):
        """ Scalar access.

        Access scalar data set by the :meth:`colorize` method.
        """
        self.modified()
        return self._scalars

    # @property
    # def draggable(self):
    #     return self._draggable

    # @draggable.setter
    # def draggable(self, value):
    #     self._draggable = value

    def colorize(self, scalars, items, range=None, gradient=None,
                 logscale=None, size=None):
        """ Colorize polygonal data.

        Colorize by assinging vertex colors or face colors. Vertex colors
        are interpolated across faces. Colors can be specified directly as
        RGB intensity triples or via a color map that maps scalar values
        to RGB values.

        Parameters
        ----------
        scalars : ~numpy.ndarray
            Scalar values. Either one scalar per item or one RGB color
            triple per item.
        items : str
            Either 'points' or 'cells'.
        range : (float, float), optional
            Lookup table range. Defaults to the range given by the
            smallest and largest scalar value.
        gradient : str, optional
            Color scheme identifier.
        logscale : bool, optional
            Toggle logarithmic scaling.
        size : int, optional
            Size of lookup table.
        """
        if scalars is not None:
            if items == 'points':
                self._set_point_scalars(scalars)
            elif items == 'cells':
                self._set_cell_scalars(scalars)
            else:
                raise ValueError(f"invalid item argument '{items}'")

            self.lookuptable(range, gradient, logscale, size)
        # else:
        #     self._reset_scalars()

    def verts(self, style=None, size=None, color=None):
        """ Vertex display.

        Set visual properties of vertices.

        Parameters
        ----------
        style : str, optional
            Either 'points' or 'spheres'. :obj:`False` to disable.
        size : int, optional
            Size in pixels.
        color : array_like, shape (3, ), optional
            Vertex color.
        """
        if style == 'points':
            self._prop.GetProperty().SetRenderPointsAsSpheres(False)
            self._prop.GetProperty().SetVertexVisibility(True)
        elif style == 'spheres':
            self._prop.GetProperty().SetRenderPointsAsSpheres(True)
            self._prop.GetProperty().SetVertexVisibility(True)
        elif style == '' or style is False:
            self._prop.GetProperty().SetVertexVisibility(False)
        else:
            self._prop.GetProperty().SetVertexVisibility(True)

        if size is not None:
            self._prop.GetProperty().SetPointSize(size)

        if color is not None:
            self._prop.GetProperty().SetVertexColor(color)

    def edges(self, style=None, width=None, color=None):
        """ Edge display.

        Set visual properties of edges.

        Parameters
        ----------
        style : str, optional
            Either 'lines' or 'tubes'. :obj:`False` to disable.
        width : int, optional
            Edge width in pixels.
        color : array_like, shape (3, ), optional
            Edge color.
        """
        if style == 'lines':
            self._prop.GetProperty().SetRenderLinesAsTubes(False)
            self._prop.GetProperty().SetEdgeVisibility(True)
        elif style == 'tubes':
            self._prop.GetProperty().SetRenderLinesAsTubes(True)
            self._prop.GetProperty().SetEdgeVisibility(True)
        elif style == '' or style is False:
            self._prop.GetProperty().SetEdgeVisibility(False)
        else:
            self._prop.GetProperty().SetEdgeVisibility(True)

        if width is not None:
            self._prop.GetProperty().SetLineWidth(width)

        if color is not None:
            self._prop.GetProperty().SetEdgeColor(color)

    def silhouette(self, style=None, width=None, color=None):
        """ Silhouette display.

        Parameters
        ----------
        style : str, optional
            Either 'lines' or 'tubes'. :obj:`False` to disable.
        width : int, optional
            Edge width in pixels.
        color : array_like, shape (3, ), optional
            Edge color.
        """
        if not hasattr(self, '_silhouette'):
            self._silhouette = None

        if style == '' or style is False:
            delete(self._silhouette)
            self._silhouette = None
            return

        if self._silhouette is None:
            outline = vtk.vtkPolyDataSilhouette()
            outline.SetInputData(self.polydata)
            outline.SetCamera(_renderer.GetActiveCamera())
            outline.SetEnableFeatureAngle(False)
            outline.SetBorderEdges(True)

            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(outline.GetOutputPort())

            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.SetPickable(False)

            if color is None:
                actor.GetProperty().SetColor(colors.black)

            if width is None:
                actor.GetProperty().SetLineWidth(2)

            add(actor)
            self._silhouette = actor
        else:
            actor = self._silhouette

        if width is not None:
            actor.GetProperty().SetLineWidth(width)

        if style == 'lines':
            actor.GetProperty().SetRenderLinesAsTubes(False)
        elif style == 'tubes':
            actor.GetProperty().SetRenderLinesAsTubes(True)

        if color is not None:
            actor.GetProperty().SetColor(color)

    def modified(self):
        """ Update notification.

        Should be called when the contents of a shared data buffer are
        modified.

        Notes
        -----
        Changing the **shape** of a shared data buffer is likely to
        result in a segmentation fault or other undefined behavior.
        """
        self._prop.GetMapper().GetInput().GetPoints().Modified()
        self._prop.GetMapper().GetInput().GetPointData().Modified()

        # There are cells that define vertices and lines. None of the
        # wrapped shapes use them.
        self._prop.GetMapper().GetInput().GetPolys().Modified()
        self._prop.GetMapper().GetInput().GetCellData().Modified()

    def _set_point_scalars(self, value):
        polydata = self._prop.GetMapper().GetInput()

        self._set_scalars(polydata.GetPointData(),
                          polydata.GetNumberOfPoints(), value)

        polydata.GetCellData().SetScalars(None)
        polydata.GetCellData().Modified()

        self._prop.GetMapper().SetScalarModeToUsePointData()

    def _set_cell_scalars(self, value):
        polydata = self._prop.GetMapper().GetInput()

        self._set_scalars(polydata.GetCellData(),
                          polydata.GetNumberOfCells(), value)

        polydata.GetPointData().SetScalars(None)
        polydata.GetPointData().Modified()

        self._prop.GetMapper().SetScalarModeToUseCellData()

    def _set_scalars(self, data, size, value):
        """ Set scalar array.

        Parameters
        ----------
        data :
        size :
        value : ~numpy.ndarray
        """
        mapper = self._prop.GetMapper()

        if np.shape(value) == (size, ):
            self._scalars = np.asarray(value)

            data.SetScalars(numpy_to_vtk(self._scalars))
            data.Modified()

            mapper.SetColorModeToMapScalars()
            mapper.SetScalarVisibility(True)
        elif np.shape(value) == (size, 3):
            self._scalars = np.asarray(value)

            data.SetScalars(numpy_to_vtk(self._scalars))
            data.Modified()

            mapper.SetColorModeToDirectScalars()
            mapper.SetScalarVisibility(True)
        else:
            raise ValueError('wrong size of scalar array')

    def _reset_scalars(self):
        polydata = self._prop.GetMapper().GetInput()

        data = polydata.GetPointData()
        data.SetScalars(None)
        data.Modified()

        data = polydata.GetCellData()
        data.SetScalars(None)
        data.Modified()

        self._prop.GetMapper().SetScalarVisibility(False)
        self._scalars = None


class _PolyMesh(PolyData):

    def _contour(self, scalars=None, *, levels=None, range=(None, None),
                width=None, style=None, color=None):
        """
        """
        if scalars is None and self._scalars is None:
            raise ValueError("required argument 'scalars' is missing")

        if scalars is not None:
            self._set_point_scalars(scalars)

        if not hasattr(self, '_contour'):
            self._contour = None

        if style == '':
            delete(self._contour)
            self._contour = None
            return

        if self._contour is None:
            lo = self._scalars.min() if range[0] is None else range[0]
            hi = self._scalars.max() if range[1] is None else range[1]

            curves = vtk.vtkContourFilter()
            curves.SetInputData(self.polydata)
            curves.GenerateValues(levels, lo, hi)

            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(curves.GetOutputPort())

            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.SetPickable(False)

            add(actor)
            self._contour = actor
        else:
            actor = self._contour

        if width is not None:
            actor.GetProperty().SetLineWidth(width)

        if style == 'lines':
            actor.GetProperty().SetRenderLinesAsTubes(False)
        elif style == 'tubes':
            actor.GetProperty().SetRenderLinesAsTubes(True)

        if color == 'scalars':
            mapper.SetColorModeToMapScalars()
            mapper.SetLookupTable(self.mapper.GetLookupTable())
            mapper.SetUseLookupTableScalarRange(True)
            mapper.SetScalarVisibility(True)
        elif color is not None:
            mapper.SetScalarVisibility(False)
            actor.GetProperty().SetColor(color)


class PolyMesh(PolyData):
    """ Polygonal mesh shape.

    Wrapper class managing the visual properties of a mesh. Instances of
    this class are typically generated using the :func:`mesh` function.

    Parameters
    ----------
    mesh : Mesh or tuple or vtkPolyData
        Polygonal mesh representation.

    Notes
    -----
    The generated :class:`PolyMesh` instance and `mesh` share their vertex
    coordinate data buffers.
    """

    def __init__(self, mesh):
        if isinstance(mesh, vtk.vtkPolyData):
            super().__init__(mesh)

            # There is no halfedge mesh instance when initializing from
            # a vtkPolyData instance.
            self._mesh = None
            self._normals = None

            if (normals := mesh.GetPointData().GetNormals()) is not None:
                self._normals = vtk_to_numpy(normals)
        else:
            # We rely on the __getitem__ method of the Mesh class to get
            # the array of point coordintaes and an iterable that can be
            # treated as list[list[int]] to specify mesh connectivity.
            super().__init__(mesh[0], polys=mesh[1])

            try:
                self.name = mesh.name
            except AttributeError:
                pass

            # Initialize private instance attributes. Can be accessed as
            # properties of the same name.
            self._mesh = mesh
            self._normals = None

        self.shading = 'flat'

    @property
    def mesh(self):
        """ Mesh access.

        A reference to the :class:`Mesh` instance used for initialization.
        """
        return self._mesh

    def normals(self, normals):
        """ Set vertex normals.

        Vertex normals influence shading calculations. In order to visualize
        normals use :meth:`vectors` instead.

        Parameters
        ----------
        normals : array_like
            Vertex normals.
        """
        if normals is None:
            # This should remove normals from the data set... the correct
            # way seems to be to remove the data array with name 'Normals'.
            # Using SetNormals(None) seem to have the same effect...
            return
        else:
            normals = np.asarray(normals)

        self._normals = normals
        self._vtk_polydata.GetPointData().SetNormals(numpy_to_vtk(normals))

    def _vectors(self, items, vectors, scale=1.0, color=colors.cornflower, *,
                id=None):
        """ Visualize vectors.

        Vectors can be assigned to vertices or faces of a mesh. In the
        latter case vectors are attached to face centers.

        Parameters
        ----------
        items : {'verts', 'cells'}
            Attach vectors to verics or cell centers.
        vectors : array_like, shape (..., 3)
            Vector field specification. The number of vectors has to match
            the number of vertices or the number of faces depending on the
            value of `items`.
        scale : float, optional
            Global scale factor. This factor only affects vector display,
            the `vectors` array is not changed in any way.
        color : array_like, shape (3,), optional
            RGB color triplet.
        id : str, optional
            Vector field identifier.

        Returns
        -------
        Arrows
            The corresponding wrapper instance.
        """
        mesh = self._mesh
        vectors = np.asarray(vectors)
        polydata = self._vtk_polydata

        if items == 'verts':
            if vectors.shape != (len(mesh.vertices), 3):
                raise ValueError()

            # polydata.GetPointData().SetVectors(numpy_to_vtk(vectors))
            points = polydata
        elif items == 'cells':
            if vectors.shape != (len(mesh.faces), 3):
                raise ValueError()

            array = numpy_to_vtk(vectors)
            array.SetName(str(id))

            # polydata.GetCellData().SetVectors(numpy_to_vtk(vectors))
            polydata.GetCellData().AddArray(array)

            points = vtk.vtkCellCenters()
            points.SetInputData(polydata)
        else:
            raise ValueError()

        arrows = _Arrows(points, vectors, name=str(id))
        arrows.scale = scale
        arrows.color = color

        add(arrows)
        return arrows

    def vectors(self, items, vectors, scale=1.0, color=colors.cornflower, *,
                name=None):
        """ Visualize vectors.

        Vectors can be assigned to vertices or faces of a mesh. In the
        latter case vectors are attached to face centers.

        Parameters
        ----------
        items : {'verts', 'cells'}
            Attach vectors to verics or cell centers.
        vectors : array_like, shape (..., 3)
            Vector field specification. The number of vectors has to match
            the number of vertices or the number of faces depending on the
            value of `items`.
        scale : float, optional
            Global scale factor. This factor only affects vector display,
            the `vectors` array is not changed in any way.
        color : array_like, shape (3,), optional
            RGB color triplet.
        name : str, optional
            Vector field identifier.

        Returns
        -------
        Arrows
            The corresponding wrapper instance.
        """
        vectors = np.asarray(vectors)

        if items == 'verts':
            if vectors.shape != (len(self._mesh.vertices), 3):
                raise ValueError()

            arrows = VertexGlyph(self._vtk_polydata, vectors, *_arrow_src(),
                                 name=name)
        elif items == 'cells':
            if vectors.shape != (len(self._mesh.faces), 3):
                raise ValueError()

            arrows = CellGlyph(self._vtk_polydata, vectors, *_arrow_src(),
                               name=name)
        else:
            raise ValueError()

        arrows.color = color
        arrows.scale = scale

        add(arrows)
        return arrows

    # @property
    # def normals(self):
    #     """ Vertex normals.

    #     Vertex normals are merely a visualization hint and result in smooth
    #     shading of the mesh.
    #     """
    #     return self._normals

    # @normals.setter
    # def normals(self, value):
    #     if value is not None:
    #         self._normals = np.asarray(value)
    #         value = numpy_to_vtk(self._normals)
    #     else:
    #         self._normals = None

    #     self._vtk_polydata.GetPointData().SetNormals(value)

    def verts(self, size=None, style=None, color=None):
        """ Vertex display.

        Set visual properties of vertices.

        Parameters
        ----------
        size : int, optional
            Size in pixels.
        style : str, optional
            Either 'points' or 'spheres', :obj:`False` to disable.
        color : array_like, shape (3, ), optional
            Vertex color.

        Notes
        -----
        Parameters with a :obj:`None` value do not affect the corresponding
        vertex display property.

        On some rendering backends vertex display only works when edges
        are displayed. For now use :func:`scatter` as a work-around.
        """
        if style == 'points':
            self._vtk_prop.GetProperty().SetRenderPointsAsSpheres(False)
            self._vtk_prop.GetProperty().SetVertexVisibility(True)
        elif style == 'spheres':
            self._vtk_prop.GetProperty().SetRenderPointsAsSpheres(True)
            self._vtk_prop.GetProperty().SetVertexVisibility(True)
        elif style == '' or style is False:
            self._vtk_prop.GetProperty().SetVertexVisibility(False)
        else:
            self._vtk_prop.GetProperty().SetVertexVisibility(True)

        if size is not None:
            self._vtk_prop.GetProperty().SetPointSize(size)

        if color is not None:
            self._vtk_prop.GetProperty().SetVertexColor(color)

    def edges(self, width=None, style=None, color=None):
        """ Edge display.

        Set visual properties of edges.

        Parameters
        ----------
        width : int, optional
            Edge width in pixels.
        style : str, optional
            Either 'lines' or 'tubes', :obj:`False` to disable.
        color : array_like, shape (3, ), optional
            Edge color.

        Notes
        -----
        Parameters with a :obj:`None` value do not affect the corresponding
        edge display property.
        """
        if style == 'lines':
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(False)
            self._vtk_prop.GetProperty().SetEdgeVisibility(True)
        elif style == 'tubes':
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(True)
            self._vtk_prop.GetProperty().SetEdgeVisibility(True)
        elif style == '' or style is False:
            self._vtk_prop.GetProperty().SetEdgeVisibility(False)
        else:
            self._vtk_prop.GetProperty().SetEdgeVisibility(True)

        if width is not None:
            self._vtk_prop.GetProperty().SetLineWidth(width)

        if color is not None:
            self._vtk_prop.GetProperty().SetEdgeColor(color)

    def texture(self, texture, uv):
        """ Texture mapping.

        Parameters
        ----------
        texture : vtkTexture or str
            Name of image file or texture instance.
        uv : ndarray
            Texture coordinates.
        """
        self._vtk_polydata.GetPointData().SetTCoords(numpy_to_vtk(uv))

        if isinstance(texture, vtk.vtkTexture):
            self._vtk_prop.SetTexture(texture)
        else:
            reader = vtk.vtkImageReader2Factory().CreateImageReader2(texture)
            reader.SetFileName(texture)
            reader.Update()

            texture = vtk.vtkTexture()
            texture.InterpolateOn()
            texture.SetInputConnection(reader.GetOutputPort())

            self._vtk_prop.SetTexture(texture)

    def contour(self, scalars, levels=10, range=(None, None), width=2,
                style='lines', color=colors.black):
        """
        """
        # The visible=False option prevents _set_points_scalars() from
        # modifying the mapper of self!
        self._set_point_scalars(np.asarray(scalars), visible=False)

        lo = self._scalars.min() if range[0] is None else range[0]
        hi = self._scalars.max() if range[1] is None else range[1]

        curves = vtk.vtkContourFilter()
        curves.SetInputData(self._vtk_polydata)
        curves.GenerateValues(levels, lo, hi)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(curves.GetOutputPort())
        mapper.SetResolveCoincidentTopologyToPolygonOffset()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetLineWidth(width)

        if style == 'lines':
            actor.GetProperty().SetRenderLinesAsTubes(False)
        elif style == 'tubes':
            actor.GetProperty().SetRenderLinesAsTubes(True)

        if color == 'scalars':
            mapper.SetColorModeToMapScalars()
            mapper.SetLookupTable(self.prop.GetMapper().GetLookupTable())
            mapper.SetUseLookupTableScalarRange(True)
            mapper.SetScalarVisibility(True)
        else:
            mapper.SetScalarVisibility(False)
            actor.GetProperty().SetColor(color)

        add(actor)
        return Prop(actor)

    def modified(self):
        """ Update notification.
        """
        super().modified()

        if (mesh := self._mesh) is not None:
            cells = vtk.vtkCellArray()

            for f in mesh.faces:
                face = vtk.vtkIdList()
                for v in f:
                    face.InsertNextId(int(v))
                cells.InsertNextCell(face)

            self._vtk_polydata.SetPolys(cells)

    # def _avg_edge_length(self):
    #     # The edge extraction filter only works when there are polygonal
    #     # cells defined! This cannot be used to compute the average edge
    #     # length of a PolyGraph instance!
    #     filter = vtk.vtkExtractEdges()
    #     filter.SetInputData(self._vtk_polydata)
    #     filter.Update()

    #     points = vtk_to_numpy(filter.GetOutput().GetPoints().GetData())
    #     edges = filter.GetOutput().GetLines()
    #     edge_iter = edges.NewIterator()

    #     min, max, sum = np.inf, 0.0, 0.0

    #     while not edge_iter.IsDoneWithTraversal():
    #         edge = edge_iter.GetCurrentCell()
    #         i, j = edge.GetId(0), edge.GetId(1)

    #         length = np.linalg.norm(points[i, :] - points[j, :])
    #         sum += length

    #         min = length if length < min else min
    #         max = length if length > max else max

    #         edge_iter.GoToNextCell()

    #     return sum / edges.GetNumberOfCells(), min, max


class _PolyGraph(PolyData):
    """ Polygonal graph.

    Parameters
    ----------
    nodes : array_like
        Node coordinate array.
    graph : csr_matrix
        Combinatorial graph definition.
    """

    def __init__(self, graph):
        points, edges = graph

        try:
            format = edges.format
        except AttributeError:
            super().__init__(points, lines=edges)
        else:
            if format == 'csr':
                # Assume csr_array representation of graph, i.e., edges
                # defined by the sparsity pattern, not by edge weights!
                rowptr = edges.indptr
                colidx = edges.indices

                # For a symmetric matrix this will define all edges twice!
                # Fix!
                edges = ((i, j) for i in range(len(rowptr)-1)
                                for j in colidx[rowptr[i]:rowptr[i+1]])

                super().__init__(points, lines=edges)
            else:
                raise ValueError()

        mapper = self._vtk_prop.GetMapper()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()

    def verts(self, style=None, size=None, color=None):
        """ Vertex display.

        Set visual properties of vertices.

        Parameters
        ----------
        style : str, optional
            Either 'points' or 'spheres', :obj:`False` to disable.
        size : int, optional
            Size in pixels.
        color : array_like, shape (3, ), optional
            Vertex color.

        Notes
        -----
        Parameters with a :obj:`None` value do not affect the corresponding
        vertex display property.

        On some rendering backends vertex display only works when edges
        are displayed. For now use :func:`scatter` as a work-around.
        """
        if style == 'points':
            self._vtk_prop.GetProperty().SetRenderPointsAsSpheres(False)
            self._vtk_prop.GetProperty().SetVertexVisibility(True)
        elif style == 'spheres':
            self._vtk_prop.GetProperty().SetRenderPointsAsSpheres(True)
            self._vtk_prop.GetProperty().SetVertexVisibility(True)
        elif style == '' or style is False:
            self._vtk_prop.GetProperty().SetVertexVisibility(False)
        else:
            self._vtk_prop.GetProperty().SetVertexVisibility(True)

        if size is not None:
            self._vtk_prop.GetProperty().SetPointSize(size)

        if color is not None:
            self._vtk_prop.GetProperty().SetVertexColor(color)

    def edges(self, style=None, width=None):
        """ Edge display.

        Set visual properties of edges.

        Parameters
        ----------
        style : str, optional
            Either 'lines' or 'tubes'.
        width : int, optional
            Edge width in pixels.

        Notes
        -----
        Parameters with a :obj:`None` value do not affect the corresponding
        edge display property.
        """
        if style == 'lines':
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(False)
        elif style == 'tubes':
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(True)

        if width is not None:
            self._vtk_prop.GetProperty().SetLineWidth(width)


class _TetrahedralMesh(Prop, PropertyMixin, MapperMixin):

    def __init__(self, data, tets):
        if isinstance(data, vtk.vtkUnstructuredGrid):
            assert False
        else:
            self._points = np.asarray(data)
            self._vtk_usgrid = vtk.vtkUnstructuredGrid()

            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(self._points))

            self._vtk_usgrid.SetPoints(points)
            self._vtk_usgrid.Allocate(len(tets))

            grid = self._vtk_usgrid

            print(len(tets))
            n = len(data)

            assert len(tets) <= 0.5 * (n*n - 3*n - 2)

            for i, tet in enumerate(tets):
                tetra = vtk.vtkIdList()

                assert len(tet) == 4

                for v in tet:
                    tetra.InsertNextId(int(v))

                grid.InsertNextCell(vtk.VTK_TETRA, tetra)
                # break

                # if i > 100:
                #     break

        mapper = vtk.vtkDataSetMapper()
        mapper.SetInputData(self._vtk_usgrid)

        # Create standard lookup table and how this table is used by
        # the mapper.
        mapper.SetLookupTable(_generic_lut())
        mapper.SetUseLookupTableScalarRange(True)
        mapper.SetScalarVisibility(False)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        # Initialize Prop base class. Mixins don't have an initializer.
        super().__init__(actor)

    def edges(self, style=None, width=None, color=None):
        """ Edge display.

        Set visual properties of edges.

        Parameters
        ----------
        style : str, optional
            Either 'lines' or 'tubes', :obj:`False` to disable.
        width : int, optional
            Edge width in pixels.
        color : array_like, shape (3, ), optional
            Edge color.

        Notes
        -----
        Parameters with a :obj:`None` value do not affect the corresponding
        edge display property.
        """
        if style == 'lines':
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(False)
            self._vtk_prop.GetProperty().SetEdgeVisibility(True)
        elif style == 'tubes':
            self._vtk_prop.GetProperty().SetRenderLinesAsTubes(True)
            self._vtk_prop.GetProperty().SetEdgeVisibility(True)
        elif style == '' or style is False:
            self._vtk_prop.GetProperty().SetEdgeVisibility(False)
        else:
            self._vtk_prop.GetProperty().SetEdgeVisibility(True)

        if width is not None:
            self._vtk_prop.GetProperty().SetLineWidth(width)

        if color is not None:
            self._vtk_prop.GetProperty().SetEdgeColor(color)


class LookupTable(Prop):
    """ Colorbar.

    Visual representation of a lookup table associated with a displayed
    shape.

    Parameters
    ----------
    actor : Prop or vtkActor
        A render object.
    """

    def __init__(self, actor, horizontal=False):
        if isinstance(actor, Prop):
            actor = actor.prop

        lut = actor.GetMapper().GetLookupTable()

        actor = vtk.vtkScalarBarActor()
        actor.SetDrawBelowRangeSwatch(lut.GetUseBelowRangeColor())
        actor.SetDrawAboveRangeSwatch(lut.GetUseAboveRangeColor())

        if horizontal:
            actor.SetOrientationToHorizontal()
            actor.SetMaximumHeightInPixels(80)
            actor.SetWidth(0.8)
            actor.SetHeight(0.2)
        else:
            actor.SetBarRatio(0.2)
            actor.SetMaximumWidthInPixels(180)

        actor.SetNumberOfLabels(5)
        actor.GetLabelTextProperty().SetFontSize(14)
        actor.SetUnconstrainedFontSize(True)
        actor.SetLookupTable(lut)

        super().__init__(actor)

    @property
    def position(self):
        """ Position property.

        Location of the lower left corner in normalized screen coordinates.
        """
        return self.prop.GetPosition()

    @position.setter
    def position(self, value):
        self.prop.SetPosition(value)
        # self.prop.Modified()

    @property
    def width(self):
        return self.prop.GetWidth()

    @width.setter
    def width(self, value):
        self.prop.SetWidth(value)

    @property
    def height(self):
        return self.prop.GetHeight()

    @height.setter
    def height(self, value):
        self.prop.SetHeight(value)

    # def _modified(self, object=None):
    #     """ Update representation.

    #     Update lookup table representation from `object`.

    #     Parameters
    #     ----------
    #     object : Shape, optional
    #         Polygonal shape instance.
    #     """
    #     if object is None:
    #         lut = self.prop.GetLookupTable()
    #     else:
    #         try:
    #             actor = object.actor
    #         except AttributeError:
    #             actor = object

    #         lut = actor.GetMapper().GetLookupTable()
    #         self.actor.SetLookupTable(lut)

    #     self.actor.SetDrawBelowRangeSwatch(lut.GetUseBelowRangeColor())
    #     self.actor.SetDrawAboveRangeSwatch(lut.GetUseAboveRangeColor())


# class RenderMesh(RenderObject):
#     """
#     """

#     def __init__(self, obj, cpts=None):
#         """
#         """
#         super().__init__(obj)

#         self._cpts = cpts
#         self._usecpts = False

#     @RenderObject.pickable.setter
#     def pickable(self, value):
#         """
#         """
#         if self._usecpts:
#             self._cpts.SetPickable(bool(value))
#         else:
#             self._actor.SetPickable(bool(value))

#     @property
#     def usecpts(self):
#         """
#         """
#         return self._usecpts

#     @usecpts.setter
#     def usecpts(self, value):
#         """
#         """
#         if self._cpts is not None:
#             self._usecpts = bool(value)

#             if self._usecpts:
#                 self._cpts.SetPickable(self._actor.GetPickable())
#                 self._actor.SetPickable(False)
#             else:
#                 self._actor.SetPickable(self._cpts.GetPickable())
#                 self._cpts.SetPickable(False)


class Texture:
    """ Texture object.

    Provides static methods to create simple textures.
    """

    @staticmethod
    def checker(size=256, stride=128, black=[0, 0, 0], white=[255, 255, 255]):
        """ Checker board texture.
        """
        data = vtk.vtkImageData()
        data.SetDimensions(size, size, 1)
        data.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 3)

        for y in range(size):
            dy = (y // stride) % 2

            for x in range(size):
                dx = (x // stride) % 2

                if (dx == 0 and dy == 0) or (dx == 1 and dy == 1):
                    pixel = black
                else:
                    pixel = white

                data.SetScalarComponentFromDouble(x, y, 0, 0, pixel[0])
                data.SetScalarComponentFromDouble(x, y, 0, 1, pixel[1])
                data.SetScalarComponentFromDouble(x, y, 0, 2, pixel[2])

        texture = vtk.vtkTexture()
        texture.SetInputData(data)
        texture.InterpolateOn()

        return texture

    @staticmethod
    def grid(size=256, stride=128, u=[255, 0, 0], v=[0, 0, 255],
             color=[255, 255, 255]):
        """ Grid texture.
        """
        data = vtk.vtkImageData()
        data.SetDimensions(size, size, 1)
        data.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 3)

        for y in range(size):
            for x in range(size):
                if y % stride == 0:
                    pixel = u
                elif x % stride == 0:
                    pixel = v
                else:
                    pixel = color

                data.SetScalarComponentFromDouble(x, y, 0, 0, pixel[0])
                data.SetScalarComponentFromDouble(x, y, 0, 1, pixel[1])
                data.SetScalarComponentFromDouble(x, y, 0, 2, pixel[2])

        texture = vtk.vtkTexture()
        texture.SetInputData(data)
        texture.InterpolateOn()

        return texture


class _MouseInteractorStyle(vtk.vtkInteractorStyleTrackballCamera):
    """ Trackball camera interactor style.

    Initialize state variables and register user defined callbacks for
    mouse and keyboard events.

    Parameters
    ----------
    lmbdown : list[callable]
        Left button press callbacks.
    lmbup : list[callable]
        Left button release callbacks.
    rmbdown : list[callable]
        Right button press callbacks.
    rmbup : list[callable]
        Right button release callbacks.
    keydown : list[callable]
        Key press callbacks.
    keyup : list[callable]
        Key release callbacks.
    mousemove : list[callable]
        Mouse move callbacks.

    Notes
    -----
    Multiple callbacks for the same type of event are invoked in the
    specified order. See :py:func:`show` for an example on how to define
    and use callback functions.
    """
    def __init__(self, lmbdown=None, lmbup=None,
                       rmbdown=None, rmbup=None,
                       keydown=None, keyup=None, mousemove=None):
        # User defined callbacks. Those callbacks are invoked in the order
        # they were passed.
        self._lmb_down_cbs = lmbdown if lmbdown is not None else []
        self._rmb_down_cbs = rmbdown if rmbdown is not None else []
        self._key_down_cbs = keydown if keydown is not None else []

        self._lmb_up_cbs = lmbup if lmbup is not None else []
        self._rmb_up_cbs = rmbup if rmbup is not None else []
        self._key_up_cbs = keyup if keyup is not None else []

        self._mouse_move_cbs = mousemove if mousemove is not None else []

        # See the vtkCommand class documentation for an enumeration of all
        # available events and their names.
        self.AddObserver("LeftButtonPressEvent", self._lmb_down_event)
        self.AddObserver("LeftButtonReleaseEvent", self._lmb_up_event)
        self.AddObserver("RightButtonPressEvent", self._rmb_down_event)
        self.AddObserver("RightButtonReleaseEvent", self._rmb_up_event)
        self.AddObserver("KeyPressEvent", self._key_press_event)
        self.AddObserver("KeyReleaseEvent", self._key_release_event)
        self.AddObserver("MouseMoveEvent", self._mouse_move_event)
        self.AddObserver("InteractionEvent", self._interaction_event)
        self.AddObserver("CharEvent", self._char_event)

    def _project(self, ren, x, y):
        """ Display to world coordinate projection.

        Helper function mainly used during vertex dragging. Relies on the
        value of :py:attr:`_picked_fac`.

        Parameters
        ----------
        ren : vtkRenderer
            The affected renderer or viewport.
        x : int
            Display x-coordinate.
        y : int
            Display y-coordinate.

        Returns
        -------
        ndarray
            World coordinates of the mapped point.

        Notes
        -----
        Display coordinates are given in pixels and determine a point in the
        active render window.
        """
        # Convert from display to world coordinates. Pixel coordinates are
        # transformed to 3D world coordinates of the corresponding point on
        # the image plane.
        p2d = vtk.vtkCoordinate()
        p2d.SetCoordinateSystemToDisplay()
        p2d.SetValue(x, y)
        p2d = np.array(p2d.GetComputedWorldValue(ren))

        # Now apply the intercept theorem. Need the eye position for that.
        # If the scale factor is 1.0 the coordinates of the corresponding
        # point on the image plane are returned.
        eye = np.array(ren.GetActiveCamera().GetPosition())
        return eye + self._picked_fac*(p2d-eye)

    def _lmb_down_event(self, irenstyle, event):
        """ LMB down event handler.

        Dispatches left mouse button press events to user defined callbacks.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as ``self``.
        event : str
            String identifier of the event: ``'LeftButtonPressEvent'``
        """
        # Get corresponding render window interactor and event location
        # in window coordinates.
        iren = irenstyle.GetInteractor()
        x, y = iren.GetEventPosition()

        # Broadcast the event to all user defined callbacks.
        for cb in self._lmb_down_cbs:
            cb(iren, x, y, event=event)

        # Forward event to the standard event handler. Without this call
        # the scene cannot be rotated.
        self.OnLeftButtonDown()

    def _lmb_up_event(self, irenstyle, event):
        """ LMB up event handler.

        Dispatch left mouse button release events to user defined callbacks.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as ``self``.
        event : str
            String identifier of the event: ``'LeftButtonReleaseEvent'``
        """
        # Get corresponding render window interactor and event location
        # in window coordinates.
        iren = irenstyle.GetInteractor()
        x, y = iren.GetEventPosition()

        # Broadcast the event to all user defined callbacks.
        for cb in self._lmb_up_cbs:
            cb(iren, x, y, event=event)

        # Hand off to standard event handler. Without this call we are
        # stuck in scene rotation mode.
        self.OnLeftButtonUp()

    def _rmb_down_event(self, irenstyle, event):
        """ RMB down event handler.

        Dispatch to user defined event callbacks. On a successful point pick
        action the interactor style changes to vertex dragging. This stops
        once the right mouse button is released.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as ``self``.
        event : str
            String identifier of the event: ``'RightButtonPressEvent'``
        """
        # Get corresponding render window interactor, viewport and event
        # location in window coordinates.
        iren = irenstyle.GetInteractor()
        x, y = iren.GetEventPosition()

        # Broadcast the event to all user defined callbacks.
        for cb in self._rmb_down_cbs:
            cb(iren, x, y, event=event)

        # Forward events to the standard event handler. Without this call
        # zooming with the right mouse button is diabled.
        self.OnRightButtonDown()

    def _rmb_up_event(self, irenstyle, event):
        """ RMB up event handler.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as ``self``.
        event : str
            String identifier of the event: ``'RightButtonReleaseEvent'``
        """
        # Get corresponding render window interactor and event location
        # in window coordinates.
        iren = irenstyle.GetInteractor()
        x, y = iren.GetEventPosition()

        # Broadcast the event to all user defined callbacks.
        for cb in self._rmb_up_cbs:
            cb(iren, x, y, event=event)

        # Hand off to the standard event handler. Without this call we
        # are stuck in zoom mode.
        self.OnRightButtonUp()

    def _mouse_move_event(self, irenstyle, event):
        """ Mouse move event observer.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as `self`.
        event : str
            String identifier of the event: 'MouseMoveEvent'.
        """
        # Get corresponding render window interactor, viewport and event
        # location in window coordinates.
        iren = irenstyle.GetInteractor()
        x, y = iren.GetEventPosition()

        # Get the affected viewport to synchronize the axes widget to the
        # current camera.
        ren = iren.FindPokedRenderer(x, y)

        # Make the axes widget jump to the active viewport. While the
        # orientation marker widget placement is relative to the renderer,
        # the camera orientation widget can only be placed in one of the
        # corners of the render window.
        widget = iren.axes_widget

        try:
            parent = widget.GetParentRenderer()
            setren = widget.SetParentRenderer
        except AttributeError:
            parent = widget.GetCurrentRenderer()
            setren = widget.SetCurrentRenderer

        # Set parent (or current) renderer and request render pass for
        # the changes to take effect.
        if parent is not ren:
            setren(ren)
            iren.Render()

        # Broadcast the event to all user defined callbacks.
        for cb in self._mouse_move_cbs:
            cb(iren, x, y, event=event)

        # Hand off to the standard event handler.
        self.OnMouseMove()

    def _key_press_event(self, irenstyle, event):
        """ Key press event observer.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as `self`.
        event : str
            String identifier of the event: 'KeyPressEvent'.
        """
        iren = irenstyle.GetInteractor()
        x, y = iren.GetEventPosition()

        key = iren.GetKeySym().lower()

        if key == 'tab':
            iren.axes_widget.SetEnabled(not iren.axes_widget.GetEnabled())
            iren.Render()

        if key == 'h':
            _commands()

        for cb in self._key_down_cbs:
            cb(iren, x, y, event=event)

        self.OnKeyPress()

    def _key_release_event(self, irenstyle, event):
        """ Key release event observer.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as `self`.
        event : str
            String identifier of the event: 'KeyReleaseEvent'.
        """
        iren = irenstyle.GetInteractor()
        x, y = iren.GetEventPosition()

        for cb in self._key_up_cbs:
            cb(iren, x, y, event=event)

        self.OnKeyRelease()

    def _char_event(self, irenstyle, event):
        """ Character event observer.

        Any button press qualifies as a character event (including
        modifier keys). Character events trigger window rendering.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as `self`.
        event : str
            String identifier of the event: 'CharEvent'.

        Notes
        -----
        This observer can be used to disable all default interactor
        keyboard commands.
        """
        # Keypresses typically invoke some computation. Start render pass
        # to update the scene.
        for iren in _interactors:
            iren.Render()

        # Uncomment this line to enable all default commands of the
        # interactor, like 'q' for quit and 'w' for wireframe rendering.
        self.OnChar()

    def _interaction_event(self, irenstyle, event):
        """ Interaction event observer.

        Dragging the mouse (moving the cursor while holding down a mouse
        button) qualifies as an interaction event.

        Parameters
        ----------
        irenstyle : vtkInteractorStyle
            The corresponding interactor style, same as `self`.
        event : str
            String identifier of the event: 'InteractionEvent'.

        Notes
        -----
        Interaction events trigger a window rendering pass.
        """
        # Synchronize windows in case some of their renderers share a
        # camera (otherwise windows would first get updated once they
        # get back mouse focus). This is purely cosmetic!
        # for iren in _interactors:
        #     iren.Render()


class _VertexDragger:

    def initiate(self, iren, x, y):
        ren = iren.FindPokedRenderer(x, y)

        # If we are not already vertex dragging we start vertex dragging.
        # There cannot be a right button press event in this state.
        if not self._active:
            # A point picker will pick points of the underlying point set
            # of a data set even if those points not part of any cell.
            #picker = vtk.vtkPointPicker()
            picker = vtk.vtkCellPicker()
            # picker.SetTolerance(0.005)
            picker.Pick(x, y, 0, ren)
            obj = picker.GetActor()

            if obj is not None:
                # Check if we may drag the picked point. If the attribute is
                # not present all points can be dragged.
                pid = picker.GetPointId()
                print(pid)

                try:
                    draggable = pid in obj.draggable_points
                except AttributeError:
                    draggable = True
                except TypeError:
                    draggable = False

                if draggable:
                    # The picked point set is reachable by the picked actor's
                    # mapper object.
                    mapper = picker.GetMapper()

                    # Enter vertex dragging state. Store all information as
                    # attributes of the interactor style object.
                    self._vertex_drag = True
                    self._picked_obj = obj
                    self._picked_pts = mapper.GetInput().GetPoints()

                    p2d = vtk.vtkCoordinate()
                    p2d.SetCoordinateSystemToDisplay()
                    p2d.SetValue(x, y)
                    p2d = np.array(p2d.GetComputedWorldValue(ren))
                    p3d = np.array(picker.GetPickPosition())

                    # Eye point position and scale factor derived from the
                    # intercept thoerem.
                    eye = np.array(ren.GetActiveCamera().GetPosition())
                    fac = np.linalg.norm(p3d-eye)/np.linalg.norm(p2d-eye)

                    # World space coordinates of the point on the image
                    # plane and of the picked point.
                    self._picked_p2d = p2d
                    self._picked_p3d = p3d
                    self._picked_pid = pid
                    self._picked_fac = fac

                    # Broadcast the event to all user defined callbacks.
                    # Pass extra vertex dragging related keyword arguments.
                    for cb in self._rmb_down_cbs:
                        cb(iren, x, y, event=event, obj=obj,
                                                    pid=pid,
                                                    p3d=p3d)

                    # Do not execute standard event handlers. This would
                    # interfere with vertex dragging behavior.
                    return

            # Broadcast the event to all user defined callbacks. This path
            # is taken if nothing was picked.
            for cb in self._rmb_down_cbs:
                cb(iren, x, y, event=event)

            # Forward events to the standard event handlers when we are not
            # in vertex drag mode.
            self.OnRightButtonDown()
        else:
            # This point should never be reached! If it happens events were
            # received from the window system in asynchronous order.
            msg = ('Right mouse button press event received before ' +
                   'it was released!')
            raise RuntimeError(msg)

    def drag(self, iren, x, y):
        ren = iren.FindPokedRenderer(x, y)

        # Update the position of actively dragged points on mouse movement.
        # We are in this state as long as the right mouse button is down.
        if self._active:
            p3d = self._project(ren, x, y)
            pid = self._picked_pid
            obj = self._picked_obj

            # An actor can provide a project method. This method acts as a
            # constraint during point dragging.
            try:
                p3d = np.asarray(obj.project(ren, pid, p3d))
            except AttributeError:
                pass

            # Update point location of the point in the corresponding
            # point set. Calling .Modified() seems not enough to update the
            # render window.
            self._picked_pts.SetPoint(pid, p3d[0], p3d[1], p3d[2])
            self._picked_pts.Modified()

            # Nudge for render window update...
            ren.GetRenderWindow().Render()

            # Broadcast the event to all user defined callbacks. Pass extra
            # keyword argument during vertex dragging.
            for cb in self._mouse_move_cbs:
                cb(iren, x, y,
                   event='MouseDragEvent', obj=obj, pid=pid, p3d=p3d)

            # Invoke the modified event. Pass the id of the modified point
            # as additinal callback data. In order to receive that data the
            # callback needs to use a corresponding decorator, e.g.
            # @vtk.calldata_type(vtk.VTK_INT) to pass integers as data.
            # self._picked_obj.Modified()
            self._picked_obj.InvokeEvent('ModifiedEvent', pid)

            # Do not execute standard event handlers. They interfere with
            # vertex dragging behavior.
            return
        else:
            # Broadcast the event to all user defined callbacks. No extra
            # argument except event identifier.
            for cb in self._mouse_move_cbs:
                cb(iren, x, y, event=event)

    def finalize(self, iren, x, y):
        ren = iren.FindPokedRenderer(x, y)

        # This is the final update of the position of actively dragged points
        # on mouse movement.
        if self._vertex_drag:
            p3d = self._project(ren, x, y)
            pid = self._picked_pid
            obj = self._picked_obj

            # An actor can provide a project method. This method acts as a
            # constraint during point dragging.
            # try:
            #     p3d = np.asarray(obj.project(ren, pid, p3d))
            # except AttributeError:
            #     pass

            # Update point location of the point in the corresponding point
            # set. Call .Modified() to queue render window update.
            # self._picked_pts.SetPoint(pid, p3d[0], p3d[1], p3d[2])
            # self._picked_pts.Modified()

            # Calling .Modified is not always enough. Nudge...
            ren.GetRenderWindow().Render()

            # Broadcast the event to all user defined callbacks with extra
            # vertex dragging keyword arguments.
            for cb in self._rmb_up_cbs:
                cb(iren, x, y,
                   event='MouseDragEnd', obj=obj, pid=pid, p3d=p3d)

            # Invoke the modified event. Pass the id of the modified point
            # as additinal callback data. In order to receive that data the
            # callback needs to use a corresponding decorator, e.g.
            # @vtk.calldata_type(vtk.VTK_INT) to pass integers as data.
            # self._picked_obj.InvokeEvent('ModifiedEvent', pid)
        else:
            # Broadcast the event to all user defined callbacks. No extra
            # keyword arguments.
            for cb in self._rmb_up_cbs:
                cb(iren, x, y, event=event)

        # Leave vertex dragging mode and hand off to standard event handlers.
        # Reset the scale factor. The _project method will now map 2D window
        # coordinates to 3D image plane point coordinates.
        self._vertex_drag = False
        self._picked_obj = None
        self._picked_fac = 1.0


if __name__ == '__main__':
    _main()
    # _test()