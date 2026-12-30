# Copyright 2024-2026, m3shware developers
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.

""" Halfedge data structure.

An orientable 2-manifold mesh (with or without boundary) is represented by
a halfedge data structure, see, e.g., [1]_. To this end the :class:`Mesh`
class manages three containers:

- a list :attr:`~Mesh.vertices` of :class:`Vertex` instances,
- a list :attr:`~Mesh.faces` of :class:`Face` instances,
- and a dictionary :attr:`~Mesh.halfedges` that maps vertex pairs to
  corresponding :class:`Halfedge` instances.

While surfaces are mainly described as triangle meshes, the halfedge data
structure is not limited to triangular faces. Vertex coordinates may live
in n-dimensional space. For the above reasons, the :class:`Mesh` class
provides only those geometric operations that do not depend on ambient
space dimension or face valence. In particular there is no default
implementation to compute face normals as those are only well defined for
planar faces in 3-space.

References
----------
.. [1] H. Brönnimann: *Designing and Implementing a General Purpose Halfedge
       Data Structure*, In Proceedings of the 5th International Workshop on
       Algorithm Engineering, 2001.
"""

from pathlib import Path
from datetime import datetime
from time import perf_counter
from copy import copy, deepcopy
from collections import defaultdict, deque
from math import sqrt, floor

import numpy as np

# In case hds.py is used as a stand-alone module we loose the ability to
# read meshes from files. Calling from_OBJ or from_OFF will still raise
# an exception.
try:
    import m3sh.obj as obj
    import m3sh.off as off
except ImportError:
    pass


# Some ideas for handling vertex coordinates in a future version. Treat
# the points attribute as vertex data. This facilitates combinatorial
# meshes without vertex coordinates.

class Mesh:
    """ Mesh kernel.

    A mesh can be built by converting a sequence of vertex coordinates and
    a sequence of face definitions to its halfedge representation.

    Parameters
    ----------
    points : array_like, optional
        Vertex coordinates. Converted to equivalent :class:`~numpy.ndarray`
        instance if not already of this type. In the latter case the mesh
        uses the `points` array directly without making a copy.
    faces : list[list[int]], optional
        Face definitions, 0-based vertex indexing. The `faces` list itself
        is not stored or modified but converted to an equivalent list of
        :obj:`Face` instances that is accessible via the :attr:`faces`
        attribute of a mesh.
    name : str, optional
        Name tag. Defaults to the class name if not specified. This value
        can be queried and changed later using the :attr:`name` property.

    See Also
    --------
    from_OBJ : Read from Wavefront OBJ file.
    from_OFF : Read from OFF (Object File Format) file.
    from_grid : Convert grid data to quadrilateral mesh.

    Notes
    -----
    If neither `points` nor `faces` is specified, an empty mesh is created.
    You may specify `points` and omit `faces` but not the other way around.
    """

    # Examples
    # --------
    # Compute and visualize the convex hull of a point set in 3-space. First
    # create a random set of points (or load a point set from file):

    # >>> import numpy as np
    # >>> rng = np.random.default_rng()
    # >>> points = rng.random((50, 3))

    # Compute the facets of the convex hull:

    # >>> from scipy.spatial import ConvexHull
    # >>> hull = ConvexHull(points)

    # Build a mesh representation. The mesh uses all points as vertices. Most
    # of them will be isolated as they are not vertices of the convex hull. We
    # can get rid of those vertices by cleaning the mesh.

    # >>> from m3sh.hds import Mesh
    # >>> mesh = Mesh(points, hull.simplices)
    # >>> mesh.clean()

    # Display the mesh

    # >>> from m3sh import vis
    # >>> polyhedron = vis.mesh(mesh)
    # >>> polyhedron.opacity = 0.7
    # >>> polyhedron.edges()

    # and the original point set

    # >>> vis.scatter(points)
    # >>> vis.show()

    def __init__(self, points=None, faces=None, *, name=None):
        # If there are faces defined, a corresponding sequence of vertex
        # coordinates has to be given.
        if points is None and faces is not None:
            raise ValueError(f"'points' cannot be None")

        # Measure mesh construction time, i.e., conversion from points
        # and faces to halfedge representation.
        start = perf_counter()

        if points is not None:
            self._points = np.asarray(points)
            self._verts = [Vertex(i, self) for i in range(len(points))]

            if self._points.base is not None:
                # Indicates that the points array is part of a larger array
                # and shared with other objects. This can be intentional
                print("'points' is a view object, consider using a copy"
                      + " to prevent unintentional data modification")
        else:
            # We don't want to fix the point dimension at this stage of
            # initialization. Any empty array could be created as
            # np.array((0, d)) where d is the number of coordinates for
            # each point.
            self._points = None
            self._verts = []

        # Used to detect and handle non-manifold vertices during mesh
        # construction and modification.
        self._vhout = {v: set() for v in self._verts}

        # A dictionary that maps pairs of vertices to halfedges. Useful
        # and efficient for checking if vertices are adjacent.
        self._halfs = dict()

        # Add all faces to the mesh. A vertex that does not get a valid
        # outgoing edge assigned during this process is disconnected from
        # all faces and not adjacent to any other vertex.
        self._faces = []

        # User defined vertex, halfedge, and face data. Each container
        # holds tuples (name, attr, default) that describe the mesh
        # attribute name, the mesh item property name and the default
        # value when adding a new mesh item of the respective type.
        self._vattr = []
        self._hattr = []
        self._fattr = []

        if faces is not None:
            # Possibly re-oriented face definitions and a list of lists
            # that describes the components of the mesh.
            # faces, components = _oriented_components(faces)

            # for component in components:
            #     for face in (faces[i] for i in component):
            #         self.add_face(face)

            for face in faces:
                self.add_face(face)

            # Typically one does not expect isolated vertices in a mesh
            # that does define faces. Such vertices might be artifacts.
            if any(v.isolated for v in self._verts):
                print('there are isolated vertices')

        # if faces is not None:
        #     for face in faces:
        #         self.add_face(face)

        #     # Typically one does not expect isolated vertices in a mesh
        #     # that does define faces. Such vertices might be artifacts.
        #     if any(v.isolated for v in self._verts):
        #         print('there are isolated vertices')

        # Vertex neighborhood iterators will not work properly in the
        # presence of non-manifold vertices.
        for v in self._verts:
            if not v._manifold:
                raise NonManifoldError(f'vertex #{v._idx} is non-manifold')

        # Set creation date and store construction time, invalid file name,
        self._date = f"{str(datetime.now())[:16]}"
        self._file = None
        self._time = perf_counter() - start

        # The property setter converts name to its corresponding string
        # representation (using str()).
        self.name = type(self).__name__ if name is None else name

    def __repr__(self):
        return (f"{type(self).__name__}(\n{repr(self._points)},\n"
                + f"{[[int(v) for v in f] for f in self]})")

    def __str__(self):
        BOLD = '\33[1m'
        CEND = '\33[0m'

        return (f"mesh instance {BOLD}{self.name}{CEND} statistics\n"
                + f"\t\u251c\u2500 {len(self.vertices)} vertices\n"
                + f"\t\u251c\u2500 {len(self.faces)} faces\n"
                + f"\t\u251c\u2500 {self._time:.2f} sec construction time\n"
                + f"\t\u2514\u2500 from file {self._file!r}")

    def __iter__(self):
        """ Face iterator.

        Visit all faces of a mesh that are not marked as deleted in order
        of ascending face indices.

        Yields
        ------
        Face
            Next face in insertion order traversal.
        """
        return (f for f in self._faces if not f._deleted)

    def __copy__(self):
        """ Shallow mesh copy.

        A shallow copy has its own unique combinatorics but shares all
        attributes with the original instance. In particular, any dictionary
        attribute that uses mesh items as keys will still use the instances
        of the original mesh as keys!

        Notes
        -----
        Copying an ndarray always results in a deep copy, hence attributes of
        this type are not shared!
        """
        start = perf_counter()
        print(f"__copy__ of {self.name!r}", end=" ... ", flush=True)

        # Allocate space using __new__(), then clone the mesh into the new
        # instance. This takes care of all mesh attributes related to its
        # combinatorics.
        mesh = type(self).__new__(type(self))
        mesh._clone_connectivity_from(self)

        # Handle all remaining mesh attributes by making shallow copies. This
        # is perfectly fine for the _*attr lists (they hold immutable items)
        # and attributes like _data, _file, _time, and _name. Not that _points
        # is an ndarray and hence copy() will result in a deep copy!
        for name, value in self.__dict__.items():
            if name not in {'_verts', '_halfs', '_faces', '_vhout'}:
                setattr(mesh, name, copy(value))

        print(f"({perf_counter() - start:.2f} sec)")
        return mesh

    def __deepcopy__(self, memo):
        """ Deep mesh copy.

        An independent copy that does not share anything with the original
        instance.
        """
        if id(self) in memo:
            return memo[id(self)]

        start = perf_counter()
        print(f"__deepcopy__ of {self.name!r}", end=" ... ", flush=True)

        mesh = type(self).__new__(type(self))
        memo[id(self)] = mesh

        vmap, hmap, fmap = mesh._clone_connectivity_from(self)

        memo.update(vmap)
        memo.update(hmap)
        memo.update(fmap)

        memo[id(self._verts)] = mesh._verts
        memo[id(self._halfs)] = mesh._halfs
        memo[id(self._faces)] = mesh._faces
        memo[id(self._vhout)] = mesh._vhout

        for v, v_new in zip(self.vertices, mesh.vertices, strict=True):
            for name, value in v.__dict__.items():
                setattr(v_new, name, deepcopy(value, memo))

        for ((v, w), h), ((v_new, w_new), h_new) in zip(
                self.halfedges.items(), mesh.halfedges.items(), strict=True):
            assert vmap[id(v)] == v_new
            assert vmap[id(w)] == w_new

            for name, value in h.__dict__.items():
                setattr(h_new, name, deepcopy(value, memo))

        for f, f_new in zip(self.faces, mesh.faces, strict=True):
            for name, value in f.__dict__.items():
                setattr(f_new, name, deepcopy(value, memo))

        # This will copy attributes like _points, _*attr, _date, etc. All
        # previously copied attributes are skipped because of memo.
        for name, value in self.__dict__.items():
            setattr(mesh, name, deepcopy(value, memo))

        print(f"({perf_counter() - start:.2f} sec)")
        return mesh

    def __bool__(self):
        return True

    def __getitem__(self, index):
        # Treat a mesh like a tuple consisting of a list of points and
        # face definitions. Both lists contain deleted items!
        if index == 0:
            return self._points
        elif index == 1:
            return (f for f in self)
            # return self._faces

        raise IndexError(f'index must be 0 or 1, got {index}')

    @property
    def points(self):
        """ Vertex coordinate array.

        Direct read and write access to vertex coordinates. Changing the
        size of the coordinate array is likely to break the halfedge data
        structure.

        Warnings
        --------
        The vertex coordinate array contains coordinate entries of deleted
        vertices. Garbage collection is performed by calling :meth:`clean`.
        """
        return self._points

    @points.setter
    def points(self, value):
        # This is inconsistent. In __init__ we use atleast_2d to convert
        # array_like data to ndarray... changed on September 25, 2026.
        self._points = np.asarray(value)

    @property
    def vertices(self):
        """ Vertex list.

        Read access to the vertex list. This list should not be modified
        directly.
        """
        return self._verts

    @property
    def faces(self):
        """ Face list.

        Read access to the face list. This list should not be modified
        directly.

        Notes
        -----
        This is not the list passed as argument `faces` during mesh
        construction but an equivalent list can be generated easily if
        needed:

        >>> faces = [[int(v) for v in f] for f in mesh]
        """
        return self._faces

    @property
    def halfedges(self):
        """ Halfedge dictionary.

        Dictionary that maps pairs of :class:`Vertex` objects to
        :class:`Halfedge` instances.

        Examples
        --------
        To visit all :class:`Halfedge` instances of a mesh one can use

        .. code-block:: python

            for h in mesh.halfedges.values():
                ...

        To directly visit halfedges as :class:`Vertex` instance pairs use

        .. code-block:: python

            for v, w in mesh.halfedges.keys():
                ...

        To check whether two vertices of a mesh are adjacent (connected
        by an edge) we can do one of the following. The resulting value
        depends on the chosen query method:

        .. code-block:: python

           (v, w) in mesh.halfedges                 # True or False
           h = mesh.halfedges[v, w]                 # may raise KeyError
           h = mesh.halfedges.get((v, w))           # can result in h = None
        """
        return self._halfs

    @property
    def size(self):
        """ Mesh size.

        A 3-tuple :math:`(|V|, |E|, |F|)` of integers holding the number
        of vertices, the number of edges, and the number of faces.

        Notes
        -----
        The numbers do not account for deleted vertices and faces. In the
        presence of deleted items the value ``len(mesh.vertices)`` (resp.
        ``len(mesh.faces)``) and the corresponding entries of ``mesh.size``
        are different!
        """
        assert len(self._halfs) % 2 == 0

        return (sum(1 for _ in self._viter()),
                len(self._halfs) // 2,
                sum(1 for _ in self._fiter()))

    @property
    def name(self):
        """ Name property.
        """
        return self._name

    @name.setter
    def name(self, value):
        self._name = str(value)

    @classmethod
    def _from_grid(cls, x, y, z=None, *, triangulate=False, name=None):
        """ Alternative constructor (legacy).

        Construct mesh from grid data. By default a quadrilateral mesh with
        `mn` faces is generated from coordinate arrays of shape `(m, n)`.

        Parameters
        ----------
        x, y : ndarray, shape (m, n)
            Coordinate arrays.
        z : ndarray, shape (m, n), optional
            Coordinate array.
        triangulate : bool, optional
            Triangulate quadrilateral faces.
        name : str, optional
            Name tag.

        Returns
        -------
        Mesh
            Mesh instance.

        Notes
        -----
        Currently no `array_like` arguments are accepted.
        """
        assert False, 'deprecated, use from_grid() instead'

        # Raises an error if x has not the proper number of axis. Shapes
        # of y (and z if not None) have to match.
        m, n = x.shape

        if y.shape != (m, n):
            raise ValueError(f"{y.shape=} != ({m}, {n})")

        if z is not None and z.shape != (m, n):
            raise ValueError(f"{z.shape=} != ({m}, {n})")

        # ravel() should not make copies and flatten in C-order, i.e.
        # rows are stored contiguously (stride n).
        if z is None:
            points = np.column_stack((x.ravel(), y.ravel()))
        else:
            points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))

        # Point cloud, faces are defined (and possibly triangulated) in the
        # nested for-loop.
        mesh = cls(points, name=name)

        for i in range(m-1):
            for j in range(n-1):
                if triangulate:
                    mesh.add_face(n*i + j, n*i + (j+1), n*(i+1) + (j+1))
                    mesh.add_face(n*i + j, n*(i+1) + (j+1), n*(i+1) + j)
                else:
                    mesh.add_face(n*i + j,
                                  n*i + j + 1,
                                  n*(i+1) + j + 1,
                                  n*(i+1) + j)

        return mesh

    @classmethod
    def from_OBJ(cls, filename, *args, quiet=False):
        """ Read mesh from Wavefront OBJ file.

        .. versionadded:: 1.1.0

        Read mesh combinatorics (face definitions) and vertex coordinates
        from an OBJ file. Additional data, like vertex normals, is read
        only on request, see the example below.

        Parameters
        ----------
        filename : str
            Name of OBJ file.
        *args
            Variable number of arguments of type :class:`str`.
        quiet : bool, optional
            Suppress console output if :obj:`True`.

        Returns
        -------
        mesh : Mesh
            Mesh instance. Reading fails if mesh combinatorics do not
            represent an orientable manifold surface mesh.
        data
            A corresponding data block of type :class:`~numpy.ndarray`
            as requested via `args`. If a data block could not be read,
            :obj:`None` is returned in its place.

        See Also
        --------
        m3sh.obj.read : Low-level read function, can read non-manifold data.

        Warnings
        --------
        This method cannot read multiple meshes from a single file! If the
        file defines multiples meshes they are interpreted as the connected
        components of a single mesh.

        Notes
        -----
        By default `filename` (without suffix) is used as the name of the
        created mesh instance. If the OBJ file defines an object name it
        is used instead.

        Examples
        --------
        Vertex normals or texture coordinates stored in an OBJ file can
        be read via

        >>> mesh, vecs, uvs = Mesh.from_OBJ(filename, 'vn', 'vt')

        Additional return values (in this case vertex normals and texture
        coordinates) are returned in the same order as they are presented
        in the argument list `args`. If the requested data is not stored
        in the file a :obj:`None` value is returned in its place.
        """
        if 'v' in args:
            raise ValueError("'v' cannot be used as argument")

        if 'f' in args:
            raise ValueError("'f' cannot be used as argument")

        if 'o' in args:
            raise ValueError("'o' cannot be used as argument")

        BOLD = '\33[1m'
        ENDC = '\33[0m'

        if not quiet:
            print(f'reading {BOLD}{Path(filename).name}{ENDC}', end=' ...',
                  flush=True)

        start = perf_counter()

        # The *data expression will assign a list of all return values that
        # correspond to *args to a list with name data.
        verts, faces, objs, *data = obj.read(filename, 'v', 'f', 'o', *args)

        if len(objs) > 1:
            print(f"\n\tfile {filename!r} defines multiple objects: {objs}")

        name = objs[0] if objs else Path(filename).stem
        file = Path(filename).name

        # Convert list of data blocks to a dictionary. Since insertion
        # order traversal is guaranteed, *data before conversion is equal
        # to *data.values() after conversion.
        data = {arg: np.asarray(block) if block else None
                for arg, block in zip(args, data, strict=True)}

        if not quiet:
            print(f' done ({perf_counter() - start:.2f} sec)') #, {merge=})')

            for arg in args:
                print(f"\t\u251c\u2500 data block '{arg}' " +
                      f"of size {np.shape(data[arg])}")

            print(f'\t\u251c\u2500 {len(verts)} vertices')
            print(f'\t\u2514\u2500 {len(faces)} faces')

        # if merge:
        #     start = time()
        #     faces = _merge(verts, faces)

        #     if not quiet:
        #         print(f'merged vertices of {CBOLD}{Path(filename).name}' +
        #               f'{CEND} by distance ({time()-start:.3f} sec)')

        if 'vn' in args:
            # Check if each vertex is assigned the normal with identical
            # index value.
            for face in faces:
                for v, _, vn in face:
                    if vn is not None and v != vn:
                        break
                else:
                    continue

                # Break outer loop. Only reached if break was executed
                # in the inner loop.
                break
            else:
                # All vertices are assigned the normal vector with
                # identical index. This is fine for mesh generation.
                mesh = cls(verts, [[v[0] for v in f] for f in faces])
                mesh.name = name
                mesh._file = file

                return mesh, *data.values()

            if not quiet:
                print(f'rebuilding normal data block of ', end='')
                print(f'{BOLD}{Path(filename).name}{ENDC}')
                print(f'\t\u251c\u2500 {len(data["vn"])} normals read')

            # Fix the normals data block such that there are as many
            # normals as vertices and both blocks correponds by index.
            # If normal indices are not specified explicitly in face
            # definitions, none of this is executed!
            idx = [set() for _ in verts]

            for face in faces:
                for v, _, vn in face:
                    idx[v].add(vn)

            # The set idx[v] now holds all indices of normals assigned
            # to vertex v. If there there are multiple normals assigned
            # (allowed by OBJ specifications) they will be averaged.
            block = data['vn']
            normals = np.empty(verts.shape)
            num_avg = 0

            for v, _ in enumerate(verts):
                cluster = idx[v]

                if len(cluster) > 0:
                    normals[v, :] = sum(block[j, :] for j in cluster)

                    if len(cluster) > 1:
                        normals[v, :] /= np.linalg.norm(normals[v, :])
                        num_avg += 1
                else:
                    normals[v, :] = np.nan

            data['vn'] = normals

            if not quiet:
                print(f'\t\u2514\u2500 {num_avg} averages performed')

        mesh = cls(verts, [[v[0] for v in f] for f in faces])
        mesh.name = name
        mesh._file = file

        if args:
            return mesh, *data.values()

        return mesh

    @classmethod
    def from_OFF(cls, filename, *args, quiet=False):
        """ Read from OFF file.

        .. versionadded:: 1.1.0

        Read mesh combinatorics (face definitions) and vertex coordinates
        from an OFF file.

        Parameters
        ----------
        filename : str
            Name of OFF file.
        *args
            Variable number of arguments. Currently all arguments are
            ignored.
        quiet : bool, optional
            Suppress console output if :obj:`True`.

        Returns
        -------
        mesh : Mesh
            Mesh instance. Reading fails if mesh combinatorics do not
            represent an orientable manifold surface mesh.
        data
            A :obj:`None` value for each data block requested via `args`.
        """
        BOLD = '\33[1m'
        CEND = '\33[0m'

        if not quiet:
            print(f'reading {BOLD}{Path(filename).name}{CEND}', end=' ...',
                  flush=True)

        start = perf_counter()
        verts, faces = off.read(filename)

        mesh = cls(verts, faces, name=Path(filename).stem)
        mesh._file = Path(filename).name

        if not quiet:
            print(f' done ({perf_counter() - start:.2f} sec)')
            print(f'\t├─ {len(verts)} vertices')
            print(f'\t└─ {len(faces)} faces')

        if args:
            return mesh, *(None for _ in args)

        return mesh

    @classmethod
    def from_grid(cls, array, *arrays, triangulate=False, order='C',
                  name=None, quiet=False):
        r""" Construct mesh from grid data.

        .. versionadded:: 1.1.0

        A quadrilateral mesh with m⋅n faces is generated from k coordinate
        arrays of shape (m, n). Alternatively a single stacked coordinate
        array of shape (m, n, k) can be provided.

        Parameters
        ----------
        array : ndarray, shape (m, n, k)
            Stacked coordinate arrays. Points in k-d space are defined by
            the last axis.
        *arrays
            Variable number of coordinate arrays of shape (m, n). If given,
            `array` has to be of shape (m, n), too.
        triangulate : bool, optional
            Triangulate quadrilateral faces.
        order : str, optional
            Flatten coordinate arrays in row-major mode 'C' or column-major
            mode 'F'.
        name : str, optional
            Name tag. Defaults to the string 'None' if not specified.
        quiet : bool, optional
            Suppress console output if :obj:`True`.

        Returns
        -------
        mesh : Mesh
            Mesh instance.

        Notes
        -----
        As a rule of thumb, use 'C' order when `meshgrid` was used with the
        'xy' option and 'F' order when `meshgrid` was used with the 'ij'
        option.

        Examples
        --------
        Create a quadrilateral mesh of the graph of :math:`\frac{1}{2}
        x^2 - y^2` over :math:`[-1, 1] \times [-1, 1]` where the interval
        in x-direction is sampled at n=10 points and the y-direction at
        m=20 points:

        >>> x = np.linspace(-1.0, 1.0, 10)
        >>> y = np.linspace(-1.0, 1.0, 20)

        Prepare the three coordinate arrays using `meshgrid` with the default
        'xy' indexing (resulting in coordinate arrays of shape (m, n) each)
        and create the mesh:

        >>> X, Y = np.meshgrid(x, y)
        >>> Z = 0.5 * X**2 - Y**2
        >>> mesh = Mesh.from_grid(X, Y, Z)

        The mesh stores rows of the grid contiguously ('C' order is used by
        default). Hence, all points of the slice ``mesh.points[i*n:(i+1)*n]``
        of length n have equal y-coordinate ``y[i]``.
        """
        if order != 'C' and order != 'F':
            raise ValueError(f"invalid order argument {order!r}")

        def face(m, n):
            # Generator function that produces the face definitions of grid
            # data with given shape (m, n).
            for major_idx in range(m - 1):
                ofs = major_idx * n

                for j in range(n - 1):
                    if triangulate:
                        yield [ofs + j, ofs + j + 1, ofs + j + n + 1]
                        yield [ofs + j, ofs + j + n + 1, ofs + j + n]
                    else:
                        yield [ofs + j, ofs + j + 1,
                               ofs + j + n + 1, ofs + j + n]

        BOLD = '\33[1m'
        CEND = '\33[0m'

        if not quiet:
            print(f"generating mesh {BOLD}{name}{CEND} from grid data ...")

        if arrays:
            # The case where all coordinates array are given as individual
            # arrays. All arrays have the same shape and are assumed to have
            # 2 axis (because it is grid data).
            if order == 'C':
                m, n = array.shape
            elif order == 'F':
                n, m = array.shape

            # All arrays have to be flattened. Each flattened array froms
            # a column of the points coordinate array of the generated mesh.
            arrays = tuple(arr.reshape(-1, order=order) for arr in arrays)
            points = np.stack(
                (array.reshape(-1, order=order), *arrays), axis=-1)
        else:
            # All coordinates are already stacked. We only need to flatten it
            # in the correct order.
            if order == 'C':
                m, n, k = array.shape
            elif order == 'F':
                n, m, k = array.shape

            points = array.reshape(-1, k, order=order)

        if not quiet:
            print(f"\t\u251c\u2500 grid shape {(m, n)}")
            print(f"\t\u2514\u2500 dimension {points.shape[-1]}")

        return cls(points, [f for f in face(m, n)], name=name)

    @classmethod
    def _from_soup(cls, points, faces):
        # If given a soup of polygons we can try to merge vertex coordinates
        # by distance, then extract a connected mesh...

        return cls()

    @classmethod
    def read(cls, filename, *args, quiet=False):
        """ Read mesh from file.

        .. versionchanged:: 1.1.0
           Added support for OFF files.

        Read mesh combinatorics and vertex coordinates from file.

        Parameters
        ----------
        filename : str
            File to read from. Currently supports OBJ and OFF file
            formats.
        *args
            Variable number of arguments of type :class:`str`. Not
            all file formats support additional arguments.
        quiet : bool, optional
            Suppress console output if :obj:`True`.

        Returns
        -------
        mesh : Mesh
            Mesh instance. Reading fails if mesh combinatorics do not
            represent an orientable manifold surface mesh.
        data
            Data blocks of type :class:`~numpy.ndarray` as requested
            via `args`. If a data block could not be read, :obj:`None`
            is returned in its place.

        See Also
        --------
        from_OBJ : read from OBJ file
        from_OFF : read from OFF file
        """
        # Reading from file adds a private attribute _file to the mesh
        # instance that holds the original file name without directory.
        match (suffix := Path(filename).suffix.lower()):
            case '.obj':
                return cls.from_OBJ(filename, *args, quiet=quiet)
            case '.off':
                return cls.from_OFF(filename, *args, quiet=quiet)

        raise ValueError(f"file format {suffix!r} not recognized")

    def write(self, filename, append=False, absolute=True, quiet=False,
              **data):
        """ Write mesh to file.

        Data arrays, like vertex normals and texture coordinates, can be
        saved by passing them as keyword arguments, see below.

        Parameters
        ----------
        filename : str
            If a file with this name already exists it will be overwritten
            unless `append` evaluates to :obj:`True`.
        append : bool, optional
            Append to file if it exists. When writing multiple meshes to
            the same file `absolute` should be set to :obj:`False`.
        absolute : bool, optional
            Pass :obj:`False` to store relative indices.
        quiet : bool, optional
            Suppress console output if :obj:`True`.
        **data
            Arbitrary number of keyword arguments.

        Warnings
        --------
        The values 'v' and 'f' may not be used as keywords since they are
        implicitly used when writing mesh data to an .obj file.

        Notes
        -----
        User defined data blocks can be written with

        >>> mesh.write('output-file.obj', tag=data)

        This assumes that ``data`` can be interpreted as a 2-dimensional
        array. The contents of each row are written to a line that starts
        with the given tag. If vertex normals are available, they can
        be stored via

        >>> mesh.write('outfile-file.obj', vn=normals)

        .. rubric:: Interfacing with Blender

        To properly orient a mesh when importing it in Blender, use Z as
        `up` and Y as `forward` direction.
        """
        BOLD = '\33[1m'                    # bold text, white on black
        CEND = '\33[0m'

        if 'v' in data.keys():
            raise ValueError("'v' may not be used as data tag")

        if 'f' in data.keys():
            raise ValueError("'f' may not be used as data tag")

        vt_given = False
        vn_given = False

        if 'vt' in data.keys():
            vt = data['vt']
            vt_given = True

            if len(vt) != len(self._points):
                msg = (f'number of texture vertices ({len(vt)}) != ' +
                       f'number of vertices ({len(self._points)})')
                raise ValueError(msg)

        if 'vn' in data.keys():
            vn = data['vn']
            vn_given = True

            if len(vn) != len(self._points):
                msg = (f'number of vertex normals ({len(vn)}) != ' +
                       f'number of vertices ({len(self._points)})')
                raise ValueError(msg)

        # Mesh uses absolute 0-based indices. The low-level write() function
        # accepts either negative or positive 0-based indices. In the latter
        # case they are transformed to 1-based indices before writing them to
        # disk. Note that 0 is never a valid index in an .obj file!
        ofs = 0 if absolute else len(self._points)

        tidx = lambda v : int(v) - ofs if vt_given else None
        nidx = lambda v : int(v) - ofs if vn_given else None

        # Using the implicit face iterator (instead of using self.faces
        # explicitly) will skip all faces of the mesh that are marked as
        # deleted.
        faces = (((int(v) - ofs, tidx(v), nidx(v)) for v in f) for f in self)

        if not quiet:
            print(f'writing {BOLD}{Path(filename).name}{CEND}', end=' ...',
                  flush=True)

        start = perf_counter()

        # Write all vertex coordinates (including unused/deleted/isolated)
        # ones. This is necessary since the faces list generated above uses
        # vertex offsets into the list of all vertices.
        obj.write(filename, append, absolute, v=self._points, f=faces, **data)

        if not quiet:
            print(f' done ({perf_counter() - start:.3} sec)')

    def add_vertex(self, point, *args, **kwargs):
        """ Create and add new vertex.

        The first vertex added to a mesh determines the dimensionality
        of the embedding space.

        Parameters
        ----------
        point : array_like or float
            Vertex coordinates.
        *args
            Variable number of scalars that are interpreted as vertex
            coordinates, see example.
        **kwargs
            Arbitrary number of attribute name and value pairs.

        Returns
        -------
        Vertex
            The newly created :class:`Vertex` instance.

        Notes
        -----
        When adding a new vertex all vertex data blocks are extended by a
        corresponding value: either by using the default value specified
        when the data block was added, or by using a value provided as
        keyword argument. Values specified as keyword arguments that don't
        fit this pattern are added as ordinary instance attributes.

        Examples
        --------
        The statement

        >>> mesh.add_vertex([1.0, 2.0, 3.0])

        is equivalent to

        >>> mesh.add_vertex(1.0, 2.0, 3.0)
        """
        point = [point, *args] if len(args) else point
        point = np.asarray(point)

        if (points := self._points) is not None:
            shape = points.shape

            # Be aware of broadcasting! Even if shapes don't match the
            # assignment to points[-1] works if shapes can be broadcast!
            points = np.resize(points, (shape[0]+1, *shape[1:]))
            points[-1] = point

            self._points = points
        else:
            # Adding the first point to the mesh fixed the point dimension
            # for all further points added.
            self._points = np.array([point])

        # New vertex object that goes to the end of the list of all
        # vertices.
        v = Vertex(len(self._verts), parent=self)

        self._verts.append(v)
        self._vhout[v] = set()
        self._add_attr_values(v, *self._vattr, **kwargs)

        # Attributes that are not managed via a corresponding mesh data
        # block become ordinary vertex instance attribute.
        for key, value in kwargs.items():
            # This calls the setter method of the property with the
            # name 'key' if it exists.
            setattr(v, key, value)

        return v

    def add_vertex_data(self, name, attr, data, default=None):
        """ Add vertex data.

        Add a data block as mesh attribute and make it accessible on a
        per vertex level. The `data` object has to allow access to data
        items using index notation.

        Parameters
        ----------
        name, attr : str
            Name of the data block and name of created vertex property. The
            data block as a whole can be accessed as ``mesh.name`` and the
            value ``data[v]`` as ``v.attr``.
        data : list or dict or ndarray
            Data object.
        default : object, optional
            Immutable default vertex attribute value.

        Notes
        -----
        Be aware that a default value of :obj:`None` is fine for ndarrays of
        floats (result in nan entries) but raises a :class:`TypeError` if
        the data type is int.

        Examples
        --------
        Add a vector field (one vector per vertex) to a mesh. Allocate and
        fill data block:

        >>> vecs = np.zeros_like(mesh.points)

        Add the data block to the mesh. The vecs array can now be accessed
        as ``mesh.vecs`` (we could have used any other name).

        >>> mesh.add_vertex_data('vecs', 'vec', vecs)
        >>> mesh.vecs is vecs
        True

        Rows of the data block can now be accessed by dot notation:

        >>> for v in mesh.vertices:
        >>>     print(v.vec)

        Special care has to be taken when adding data to an empty mesh.
        Assume that we want to add data items of a given shape to vertices.
        An empty data block of type :class:`~numpy.ndarray` of the correct
        shape can be added via

        >>> mesh.add_vertex_data('some_data', 'data', np.zeros((0, *shape)))
        """
        # Properties are added on a class level, the actual data block only
        # to the current instance. This means that properties are available
        # for all instances but accessing the data block will fail.

        def get(vertex):
            assert not vertex._deleted
            return getattr(vertex._mesh, private_name)[vertex]

        def set(vertex, value):
            getattr(vertex._mesh, private_name)[vertex] = value

        def get_data(mesh):
            return getattr(mesh, private_name)

        def set_data(mesh, value):
            setattr(mesh, private_name, value)

        def del_data(mesh):
            for i, (data_name, _, _) in enumerate(mesh._vattr):
                if data_name == private_name:
                    del mesh._vattr[i]

            delattr(mesh, private_name)

        # The hidden, i.e., private, name of the attribute used for direct
        # access of the data block. If an attribute of the same name exists
        # it is replaced without warning!
        setattr(self, (private_name := '_' + name), data)

        # Store name and type of attribute. Memory management functions need
        # this information.
        for i, (data_name, _, _) in enumerate(self._vattr):
            if data_name == private_name:
                self._vattr[i] = private_name, attr, default
        else:
            self._vattr.append((private_name, attr, default))

        # Attribute access via properties. One global property bound to the
        # mesh and a local property bound to vertices.
        setattr(self.__class__, name, property(get_data, set_data, del_data))
        setattr(Vertex, attr, property(get, set))

    def add_face(self, face, *args, **kwargs):
        """ Create and add new face.

        Vertex identifiers used in the definition of a face have to
        refer to existing vertices of the mesh.

        Parameters
        ----------
        face : list[int] or list[Vertex]
            Combinatorial face definition.
        *args
            Variable number of :class:`Vertex` or :class:`int` arguments.
        **kwargs
            Arbitrary number of attribute name and value pairs.

        Returns
        -------
        Face
            The newly created :class:`Face` instance.
        """
        # Number of vertices of the face, same as the number of edges
        # that bound the face.
        face = [face, *args] if len(args) else face
        n = len(face)

        # Check for degeneracies: All vertices have to be topologically
        # different. If this test is passed there still need to be at
        # least three vertices. Duplicate coordinates are not a problem.
        if len(set(face)) != n:
            raise ValueError(f"face {face} contains duplicate vertices")

        if n < 3:
            raise ValueError(f"face {face} has less than three vertices")

        # Check consistency pre-conditions on vertex attributes. Failing
        # indicates an invalid halfedge data structure.
        for k in face:
            v = self._verts[k]

            assert not v._deleted or not self._vhout[v]
            assert v._halfedge is not None or not self._vhout[v]

        f = Face(len(self._faces))          # new face object
        edge_loop = []                      # halfedge loop around face

        # Dry run. Raising an error at this point will leave the halfedge
        # data structure intact!
        for k in range(n):
            v = self._verts[face[k]]
            w = self._verts[face[(k + 1) % n]]
            h = self._halfs.get((v, w), None)

            if h is not None and h._face is not None:
                msg = f'edge ({v._idx}, {w._idx}) is non-manifold'
                raise NonManifoldError(msg)

        # Add/process edges of the given face. The _add_halfedge method
        # may raise a NonManifoldError. If vertex indices are out of
        # bounds an IndexError is raised in the loop.
        for k in range(n):
            v = self._verts[face[k]]
            w = self._verts[face[(k + 1) % n]]
            h = self._add_halfedge(v, w)

            edge_loop.append(h)

        # Proceed with linking mesh items together. The _pair attribute
        # of h was set by _add_halfedge if the pair was already mapped.
        for h in edge_loop:
            h._face = f
            h._origin._halfedge = h

            # A halfedge should always have a pair. Create a boundary
            # edge if the pair does not exist yet.
            if h._pair is None:
                self._add_halfedge(h._target, h._origin)

        self._faces.append(f)               # add face
        f._halfedge = edge_loop[0]          # set incident halfedge

        # Take care of next and prev halfedge pointer around the inner
        # edge loop of the face.
        for i in range(n):
            j = (i + 1) % n

            edge_loop[i]._next = edge_loop[j]
            edge_loop[j]._prev = edge_loop[i]

        # The interior edge loop of a face is already complete. We need to
        # take care of the outer loop. To do this we rely on the correctly
        # set pair pointers and prev/next pointers of the inner loop.
        for h in edge_loop:
            ph = None                       # previous halfedge, if any
            hh = h                          # initialize iteration

            # Rotate the edge h = (v, w) as long as possible clockwise
            # around its origin v until we reach the boundary. There is
            # nothing to do if we circulate back to h itself.
            while True:
                if hh._pair._face is None:
                    ph = hh._pair
                    break

                hh = hh._pair._next

                if hh is h:
                    break

            hh = h                          # reset iteration variable

            # If ph was set, halfedge h is now rotated counterclockwise
            # about its origin v until we reach the boundary.
            while ph is not None:
                hh = hh._prev._pair

                if hh is h:
                    # This branch should never be taken. There's no
                    # recovery from this problem.
                    msg = f'vertex #{h._origin._idx} is non-manifold'
                    raise NonManifoldError(msg)

                if hh._face is None:
                    # We reached the boundary again. Link the halfedges.
                    hh._prev = ph
                    ph._next = hh

                    break

        self._add_attr_values(f, *self._fattr, **kwargs)

        # Attributes that are not managed via a corresponding mesh data
        # block become ordinary face instance attributes.
        for key, value in kwargs.items():
            # This calls the setter method of the property with the
            # name 'key' if it exists, i.e., for managed attributes we
            # set the same value as done in the previous loop (could be
            # avoided with an if-condition).
            setattr(f, key, value)

        return f

    def add_face_data(self, name, attr, data, default=None):
        """ Add face data.

        Add a data block as mesh attribute and make it accessible on a
        per face level. The `data` object has to allow access to data
        items using index notation.

        Parameters
        ----------
        name, attr : str
            Name of the data block and name of face property. The data
            block as a whole can be accessed as ``mesh.name`` and the
            value ``data[f]`` as ``f.attr``.
        data : list or dict or ndarray
            Data object.
        default : object, optional
            Immutable default face attribute value.
        """

        def get(face):
            assert not face._deleted
            return getattr(face.halfedge.origin._mesh, private_name)[face]

        def set(face, value):
            getattr(face.halfedge.origin._mesh, private_name)[face] = value

        def get_data(mesh):
            return getattr(mesh, private_name)

        def set_data(mesh, value):
            setattr(mesh, private_name, value)

        def del_data(mesh):
            for i, (data_name, _, _) in enumerate(mesh._fattr):
                if data_name == private_name:
                    del mesh._fattr[i]

            delattr(mesh, private_name)

        # The hidden name for direct access of the attribute data block. Do
        # not unintentionally overwrite existing data.
        setattr(self, (private_name := '_' + name), data)

        # Store name and type of attribute. Memory management functions need
        # this information.
        for i, (data_name, _, _) in enumerate(self._fattr):
            if data_name == private_name:
                self._fattr[i] = private_name, attr, default
        else:
            self._fattr.append((private_name, attr, default))

        # Attribute access via properties. One global property bound to
        # the mesh and local properties bound to faces.
        setattr(self.__class__, name, property(get_data, set_data, del_data))
        setattr(Face, attr, property(get, set))

    def add_halfedge_data(self, name, attr, data, default=None):
        """ Add halfedge data.

        Add a data block as mesh attribute and make it accessible on a
        per halfedge level. The `data` object has to allow access to data
        items using index notation.

        Parameters
        ----------
        name, attr : str
            Name of the data block and name of halfedge property. The data
            block as a whole can be accessed as ``mesh.name`` and the
            value ``data[h]`` as ``h.attr``.
        data : dict
            Data object.
        default : object, optional
            Immutable default halfedge attribute value.
        """

        def get(halfedge):
            assert not halfedge._deleted
            return getattr(halfedge.origin._mesh, private_name)[halfedge]

        def set(halfedge, value):
            getattr(halfedge.origin._mesh, private_name)[halfedge] = value

        def get_data(mesh):
            return getattr(mesh, private_name)

        def set_data(mesh, value):
            setattr(mesh, private_name, value)

        def del_data(mesh):
            for i, (data_name, _, _) in enumerate(mesh._hattr):
                if data_name == private_name:
                    del mesh._hattr[i]

            delattr(mesh, private_name)

        # Halfedges have no __index__ method. They can only be used to look
        # up values in a dictionary!
        if not isinstance(data, dict):
            raise ValueError("data block has to be of type 'dict'")

        # The hidden name for direct access of the attribute data block. Do
        # not unintentionally overwrite existing data.
        setattr(self, (private_name := '_' + name), data)

        # Store name and type of attribute. Memory management functions need
        # this information.
        for i, (data_name, _, _) in enumerate(self._hattr):
            if data_name == private_name:
                self._hattr[i] = private_name, attr, default
        else:
            self._hattr.append((private_name, attr, default))

        # Attribute access via properties. One global property bound to
        # the mesh and local properties bound to halfedges.
        setattr(self.__class__, name, property(get_data, set_data, del_data))
        setattr(Halfedge, attr, property(get, set))

    def boundaries(self, vertices=True, ccw=True):
        """ Extract boundary components.

        By default, boundary curves are returned in counterclockwise
        orientation, i.e., positively oriented with respect to the mesh
        orientation.

        Parameters
        ----------
        vertices : bool, optional
            If :obj:`True` boundaries are represented as lists of boundary
            vertices. Alternatively, if :obj:`False`, boundary curves are
            represented as lists of halfedges.
        ccw : bool, optional
            Pass :obj:`False` to reverse the orientation of boundary loops.

        Returns
        -------
        list[list[Vertex|Halfedge]]
            Boundary components. Empty for closed meshes.
        """
        boundaries = []
        visited_edges = set()

        for halfedge in self.halfedges.values():
            # Find a boundary halfedge that has not been visited before.
            # The corresponding boundary component has not been traced yet.
            if halfedge.boundary and halfedge not in visited_edges:
                component = []
                h = halfedge

                # Sanity check. Should be removed later or turned off by
                # running Python with the '-O' command line option.
                assert h.pair not in visited_edges

                # The current halfedge h belongs to an undiscovered boundary
                # component. We follow the .prev/.next pointers until we
                # reach h again.
                while True:
                    if vertices:
                        component.append(h.target)
                    else:
                        component.append(h.pair if ccw else h)

                    # Mark current edges as visited and advance to next edge
                    # according to ccw value.
                    visited_edges.add(h)
                    h = h.prev if ccw else h.next

                    if h is halfedge:
                        break

                    # There is a topological problem if hh or its pair have
                    # been visited before!
                    assert h not in visited_edges
                    assert h.pair not in visited_edges

                boundaries.append(component)

        return boundaries

    def _clear(self):
        """ Clear all mesh items (deprecated).
        """
        # Instead of clearing attributes individually, bring self into a
        # state similar to calling __new__().
        for name in list(self.__dict__.keys()):
            delattr(self, name)

        # # Alternative to the delete all attributes approach, This will also
        # # reset the point dimensionality. See __init__().
        # self._points = None

        # # Lists and dictionary attributes are cleared in place instead of
        # # resetting them to a new empty container.
        # self._verts.clear()
        # self._halfs.clear()
        # self._faces.clear()
        # self._vhout.clear()

        # # Clear the data blocks of all managed attributes/properties. Do
        # # not remove the attribute itself.
        # for name, *_ in chain(self._vattr, self._hattr, self._fattr):
        #     data = getattr(self, name)

        #     try:
        #         data.clear()
        #     except AttributeError:
        #         # In-place array resizing. This could be deprecated in a
        #         # future NumPy version.
        #         # data.resize((0, *data.shape[1:]), refcheck=False)

        #         data = np.resize(data, (0, *data.shape[1:]))
        #         setattr(self, name, data)

        # # The names of attributes that should not be removed for the current
        # # instance. Do not remove essential attributes, always compare with
        # # the __init__() method.
        # names = {attr[0] for attr in chain(self._vattr,
        #                                    self._hattr,
        #                                    self._fattr)}

        # names |= {'_points', '_verts', '_faces', '_halfs', '_vhout',
        #           '_vattr',  '_hattr', '_fattr', '_date', '_time', '_name',
        #           '_file'}

        # for name in list(self.__dict__.keys()):
        #     if name not in names:
        #         delattr(self, name)

    def clean(self):
        """ Garbage collection.

        Removes all deleted mesh items from the respective containers.
        """

        def shrink(data, items, idx, name):
            """ Shrink data block.

            Parameters
            ----------
            data : list or dict or ndarray
                The data block.
            items : list or dict
                Corresponding mesh items, i.e., the vertices, faces, or
                halfedges of the mesh (before shrinking those containers).
            idx : list or None
                The list of live mesh items, None if `items` is the
                halfedge dictionary.
            name : str
                The private name of the data block, i.e., the name of the
                mesh attribute used to access the data.
            """
            if isinstance(data, list):
                data[:] = (data[item] for item in items if not item._deleted)
            elif isinstance(data, dict):
                for key in data.keys():
                    if key._deleted:
                        del data[key]
            elif isinstance(data, np.ndarray):
                setattr(self, name, data[idx])
            else:
                raise TypeError(f"not supported: {type(data)}")

        assert len(self._points) == len(self._verts)

        # Invalidate all attributes of vertices to be removed from the mesh.
        # This should prevent accidental access by triggering assertions and
        # raising exceptions by references outside the mesh instance.
        for v in self._verts:
            if v._deleted:
                del self._vhout[v]
                v._invalidate()

        # Find the indices of vertices *not* marked for deletion. Calculate
        # the shape of the compressed coordinate array.
        vidx = [i for i, v in enumerate(self._verts) if not v._deleted]
        fidx = [i for i, f in enumerate(self._faces) if not f._deleted]

        # Move the coordinates of live vertices to the front of the point
        # array, preserving their relative order. Then compress the array.
        self._points = self._points[vidx]

        # Advanced indexing (vidx is always a list, possibly empty) always
        # results in an independent copy!
        assert self._points.base is None

        # Use this if clean() should behave like clear() in the case when
        # all vertices get deleted, i.e., reset the point dimensionality.
        # if len(vidx):
        #     self._points = self._points[vidx]
        # else:
        #     self._points = None

        # Attribute data blocks have to be rearranged before changing the
        # corresponding mesh item container!
        for attr, items, idx in zip((self._vattr, self._hattr, self._fattr),
                                    (self._verts, self._halfs, self._faces),
                                    (vidx, None, fidx)):
            for name, *_ in attr:
                shrink(getattr(self, name), items, idx, name)

        # Update vertex container to skip all unused vertices. Update all
        # vertex indices afterwards.
        self._verts[:] = (v for v in self._verts if not v._deleted)

        for i, v in enumerate(self._verts):
            v._idx = i

        # Remove deleted halfedges from the halfedge container. Invalidate
        # all their attributes.
        for key, h in self._halfs.items():
            if h._deleted:
                # This should never be reached. By design there should
                # not be any halfedges marked as deleted in the dictionary.
                raise RuntimeError('halfedge structure seems corrupt')

                # If we ever allow deleted halfedges in the dictionary, this
                # should be the actions taken:
                h = self._halfs.pop(key)
                h._invalidate()

        # This is experimental and needs testing -------------------------
        #
        # Mapped values are not deleted from the data block when a halfedge
        # is implicitly removed by connectivity modification. This is on
        # purpose to allow access when those halfedges are chached outside
        # the mesh instance. When calling clean() those values should be
        # removed by shrinking the dictionary to only map live halfedges.
        # for name, *_ in self._hattr:
        #     data = getattr(self, name)
        #     setattr(self, name, {h: data[h] for h in self._halfs.values()})

        # Invalidate all attributes of faces to be removed from the mesh.
        for f in self._faces:
            if f._deleted:
                f._invalidate()

        # Update face container to skip all unwanted faces. Afterwards
        # update all face indices.
        self._faces[:] = (f for f in self._faces if not f._deleted)

        for i, f in enumerate(self._faces):
            f._idx = i

    def _clone(self, mesh):
        """ In-place mesh copy (deprecated, use copy() instead).

        Implements assignment operator like behavior. Performs the same
        operation as :meth:`copy` but assigns the result to the calling
        mesh instance.

        Parameters
        ----------
        mesh : Mesh
            Source mesh.
        """

        def dict_copy(data, map):
            # The map argument provides a mapping of keys. Mapped values
            # are just assigned and not copied.
            data_copy = dict()

            for key, value in data.items():
                # This could be used to make copies of ndarrays stored
                # as dictionary values -- but makes copy() inconsistent.
                data_copy[map[key]] = value

            return data_copy

        vmap, hmap, fmap = self._clone_connectivity_from(mesh)

        # Since _points is of type ndarray, this is a deep copy, i.e. no
        # parts of the vertex coordinate data buffers are shared.
        self._points = mesh._points.copy()

        # Clear data blocks in the target mesh. Some of them may have already
        # been removed from the source mesh.
        for attr in (self._vattr, self._hattr, self._fattr):
            for private_name, _, _ in attr:
                delattr(self, private_name)

        # Shallow copies of lists that hold tuples (immutable, no point
        # in making a deep copy).
        self._vattr = mesh._vattr.copy()
        self._hattr = mesh._hattr.copy()
        self._fattr = mesh._fattr.copy()

        # Copy all data blocks. Shallow copies, except for ndarray, custom
        # method to handle dictionary copies.
        for attr, map in zip((mesh._vattr, mesh._hattr, mesh._fattr),
                             (vmap, hmap, fmap)):
            for private_name, _, _ in attr:
                data = getattr(mesh, private_name)

                if isinstance(data, dict):
                    setattr(self, private_name, dict_copy(data, map))
                else:
                    setattr(self, private_name, data.copy())

        return self

    def copy(self):
        """ Mesh copy.

        Duplicate combinatorics and make shallow copies of mesh attributes.
        For attributes of type ndarray this results in deep copies.

        Returns
        -------
        Mesh
            Copy of the mesh.

        Notes
        -----
        This is equivalent to "copy.copy(mesh)". If the mesh contains user
        defined  attributes that hold reference to mesh items a deep copy is
        more appropriate. A deep copy is obtained via "copy.deepcopy(mesh)".

        Think of what :func:`~copy.copy` would do with your attributes and
        then decide for a shallow copy or a deep copy.
        """
        return copy(self)

    def delete_vertex(self, vertex, fill=None):
        """ Delete vertex.

        Delete vertex and optionally fill the formed hole.

        Parameters
        ----------
        vertex : Vertex
            Vertex instance.

            .. versionchanged:: 1.1.0 No longer accepts integer arguments.
        fill : {None, 'tri', 'ngon'}, optional
            Pass 'tri' to triangulate the hole or 'ngon' to turn it into
            a polygonal face.

            .. versionchanged:: 1.1.0 Hole filling is currently disabled.
        """
        # Returns
        # -------
        # Face or list[Face]
        #     The faces used to patch the hole or :obj:`None` if hole
        #     filling was not requested.

        v = self._verts[vertex]

        if (v is not vertex) or (vertex._mesh is not self):
            raise ValueError("'vertex' does not belong to this mesh")

        # This should either be turned into a warning or a return statement.
        # A warning might still be a good idea!
        if v._deleted:
            return

        if v.isolated:
            v._deleted = True
        else:
            # Collect all faces incident with vertex v. Use _vhout[v] to
            # to treat non-manifold vertices correctly.
            faces = [h.face for h in self._vhout[v] if h.face is not None]

            for f in faces:
                self.delete_face(f, del_isolated_verts=True)

        if fill is not None:
            raise NotImplementedError('hole filling disabled')

        # elif not v._manifold:
        #     if fill is not None:
        #         raise NonManifoldError('cannot fill hole formed by ' +
        #                                'deleting a non-manifold vertex')

        #     # Collect all faces incident with vertex v. Use _vhout[v] to
        #     # to treat non-manifold vertices correctly.
        #     faces = [h.face for h in self._vhout[v] if h.face is not None]

        #     for f in faces:
        #         self.delete_face(f, del_isolated_verts=True)
        # else:
        #     boundary = v.boundary

        #     while not v._deleted:
        #         h = v._halfedge
        #         left = h.face
        #         right = h.pair.face

        #         while True:
        #             next = h.next
        #             self.delete_halfedge(h, del_isolated_verts=True)

        #             if next.face is left and next.pair.face is right:
        #                 h = next
        #             else:
        #                 break

        #     if fill is None:
        #         if not boundary:
        #             self.delete_face(right, del_isolated_verts=True)
        #     else:
        #         if not boundary:
        #             if fill == 'tri':
        #                 raise NotImplementedError('fill method missing')
        #         else:
        #             raise NotImplementedError('fill method missing')

    def delete_face(self, face, del_isolated_verts=True):
        """ Delete face.

        Vertices of `face` rendered isolated by the combinatorial face
        removal can be kept as isolated vertices or be marked as deleted.

        Parameters
        ----------
        face : Face or int
            Face identifier.
        del_isolated_verts : bool, optional
            Mark isolated vertices for deletion.

        Notes
        -----
        The deleted face is not removed from the mesh's face container
        immediately. It is marked as deleted and removed from the face
        container when calling :meth:`clean`.
        """
        f = self._faces[face]
        assert not f._deleted

        # Get halfedges bordering the face. Nothing to do for an empty
        # face.
        edge_loop = [h for h in f._hiter()]

        # A boundary face gets merged with the adjacent boundary component.
        # Halfedges that connect the face with the boundary are deleted.
        for h in edge_loop:
            if not h._pair._face:
                self.delete_halfedge(h, del_isolated_verts)
            else:
                h._face = None

        # Finally mark the face as deleted.
        f._deleted = True

    def delete_halfedge(self, halfedge, del_isolated_verts=True):
        """ Merge adjacent faces.

        Merges the incident faces of an edge. Merging across a boundary
        edge will delete the incident non-boundary face. Vertices of
        `halfedge` rendered isolated by the change in mesh combinatorics
        can be kept as isolated vertices or be marked as deleted.

        Parameters
        ----------
        halfedge : Halfedge
            The halfedge that spans the edge to be deleted.
        del_isolated_verts : bool, optional
            Mark isolated vertices for deletion.

        Raises
        ------
        NonManifoldError
            If the operation leads to invalid combinatorics.

        Returns
        -------
        Face
            The merged face or :obj:`None` when merging across the
            boundary. For interior `halfedge`, this is equal to the
            face to its right.

        Notes
        -----
        This operation may create *dangling (half)edges*, i.e., halfedges
        where ``h.pair`` equals ``h.next``.
        """
        assert not halfedge._deleted

        # If halfedge is a boundary halfedge we replace it with its pair
        # if this is not at the boundary. In case of dangling edges both
        # halfedges can be boundary halfedges.
        if halfedge._face is None and halfedge._pair._face is not None:
            halfedge = halfedge._pair

        # The face to the left of halfedge gets merged with the face to
        # the right. Neither halfedge nor its pair may be used as the
        # halfedge attribute of this face.
        if halfedge._pair._face is not None:
            # This path is only taken if neither halfedge nor its pair
            # are boundary halfedges.
            h = halfedge._pair._face._halfedge

            # Walk around the right hand side face and try to find an
            # alternative value for its halfedge attribute.
            while h is halfedge or h is halfedge._pair:
                h = h._next

                if h is halfedge._pair._face._halfedge:
                    break

            # If no alternative was found there is no way to continue
            # without corrupting the halfedge data structure.
            if h is halfedge or h is halfedge._pair:
                raise NonManifoldError('halfedge deletion failed')

            halfedge._pair._face._halfedge = h

        # Make sure that the deleted halfedge is not stored as the
        # outgoing halfedge of its origin.
        v = halfedge._origin

        for h in self._vhout[v]:
            if h is not halfedge:
                v._halfedge = h
                break

        # If no alternative outgoing halfedge could be found, vertex v
        # is a dangling vertex and becomes unused after the halfedge is
        # removed.
        if v._halfedge is halfedge:
            if del_isolated_verts:
                v._deleted = True
            else:
                v._halfedge = None

        # Perform the same steps for halfedge.pair since this will also
        # get removed.
        w = halfedge._pair._origin

        for h in self._vhout[w]:
            if h is not halfedge._pair:
                w._halfedge = h
                break

        if w._halfedge is halfedge._pair:
            if del_isolated_verts:
                w._deleted = True
            else:
                w._halfedge = None

        # The face that survives the merge operation. Can be None if a
        # boundary face gets deleted by the merge.
        face = halfedge._pair._face

        # The two faces indicent with halfedge get merged. If they are
        # equal the deleted halfedge is a dangling edge.
        if halfedge._pair._face is not halfedge._face:
            halfedge._face._deleted = True
            h = halfedge._next

            # All halfedges of the face to the left get assgined to
            # the face on the right hand side of the halfedge. We do
            # not change attributes of halfedge itself.
            while True:
                h._face = face
                h = h._next

                if h is halfedge:
                    break

        # Remove the pair of halfedges from face defining halfedge loops.
        # Then pop from the halfedge dictionary.
        halfedge._prev._next = halfedge._pair._next
        halfedge._pair._next._prev = halfedge._prev

        halfedge._next._prev = halfedge._pair._prev
        halfedge._pair._prev._next = halfedge._next

        self._pop_halfedge(halfedge)
        self._pop_halfedge(halfedge._pair)

        assert not v._deleted or not self._vhout[v]
        assert not w._deleted or not self._vhout[w]

        assert v._halfedge is not None or not self._vhout[v]
        assert w._halfedge is not None or not self._vhout[w]

        return face

    def _collapse_halfedge(self, halfedge, point=None, del_target=True,
                           *, check=True):
        """ Perform edge collapse.

        Collapse `halfedge` into its :attr:`~Halfedge.origin` vertex. By
        default, the :attr:`~Halfedge.target` vertex of `halfedge` is
        marked as deleted but it can also be kept as an isolated vertex.

        Parameters
        ----------
        halfedge : Halfedge
            Halfedge to be contracted.
        point : array_like, optional
            Coordinates of collapse location.
        del_target : bool, optional
            Mark target vertex as deleted.
        check : bool, optional
            Pass :obj:`False` to skip collapsibility test.

        Raises
        ------
        ValueError
            If `halfedge` is a boundary halfedge.

        Returns
        -------
        Vertex
            Reference to the :attr:`~Halfedge.origin` of `halfedge` or
            :obj:`None` in case of failure (the latter behavior requires
            ``check=True``).

        Notes
        -----
        It is assumed that the applicability of an edge collapse has been
        checked for explicitly via :attr:`~Halfedge.collapsible` when
        skipping the test.
        """

        def prepare_he_loop(h, set_origin_halfedge=True):
            # The length of a face defining loop of halfedges. For a
            # boundary halfedge this is the length of the boundary.
            loop_len = h._compute_loop_len()

            # If the face to the left is a triangle it will disappear
            # during the halfedge collapse operation.
            if loop_len == 3:
                # There has to be a face, otherwise the edge cannot be
                # collapsed because of topological problems.
                h._face._deleted = True

                # The vertex opposite the halfedge. Ensure its outgoing
                # halfedge is valid after the collapse.
                v = h._next._target
                v._halfedge = h._next._pair

                # Remove halfedges of the interior edge loop from the
                # halfedge container.
                self._pop_halfedge(h._prev)
                self._pop_halfedge(h._next)

            # Lazy property management. This could go inside an else
            # block (no effect for triangular faces).
            if h._face is not None:
                h._face._valence = None

            # Remove halfedge from halfedge dictionary. Sets its status
            # to deleted.
            self._pop_halfedge(h)

            # Ensure the outgoing halfedges of origin stays valid after
            # the halfedge is collapsed.
            if set_origin_halfedge:
                h._origin._halfedge = h._prev._pair

            return loop_len

        def glue_he_faces(h):
            # Glue previous and next halfedge of an edge of a triangle.
            h._prev._pair._pair = h._next._pair
            h._next._pair._pair = h._prev._pair

        # Early exit if halfedge cannot be collapsed. Return None value to
        # signal failure.
        if halfedge._deleted or (check and not halfedge.collapsible):
            return None

        if halfedge._face is None:
            raise ValueError('boundary halfedge cannot be collapsed - ' +
                             'use its pair')

        lt_len = prepare_he_loop(halfedge)
        rt_len = prepare_he_loop(halfedge._pair, set_origin_halfedge=False)

        origin = halfedge._origin
        target = halfedge._target

        # All halfedges starting at target now start at origin. The target
        # vertex itself will be unused after the collapse is complete.
        for h in target._hiter():
            # Do not modify combinatorial attributes of halfedges that are
            # no longer used by the new mesh. This makes it easy to undo a
            # halfedge collapse operation later.
            if h is not halfedge._pair:
                if lt_len > 3 or h is not halfedge._next:
                    self._set_origin(h, origin)

                if rt_len > 3 or h._pair is not halfedge._pair._prev:
                    self._set_target(h._pair, origin)

        # Now either glue two halfedges together to delete a neighboring
        # triangle or skip a halfedge if case of larger face valence.
        if lt_len == 3:
            glue_he_faces(halfedge)
        else:
            halfedge._prev._next = halfedge._next
            halfedge._next._prev = halfedge._prev

        if rt_len == 3:
            glue_he_faces(halfedge._pair)
        else:
            halfedge._pair._prev._next = halfedge._pair._next
            halfedge._pair._next._prev = halfedge._pair._prev

        # The target vertex is now disconnected from the mesh. Keep it
        # as isolated vertex or mark it for deletion.
        if del_target:
            # Mark target vertex as deleted. Note that the vertex keeps
            # its outgoing halfedge.
            halfedge._target._deleted = True
        else:
            halfedge._target._halfedge = None

        # For consistency of the hds state, the set of outgoing halfedges
        # has to be empty, no matter if we mark it as deleted or not.
        assert not self._vhout[halfedge._target]

        # Move vertex v to its new location. Can raise ValueError if
        # point could not be broadcast to the correct point shape.
        if point is not None:
            halfedge._origin.point = point

        return halfedge._origin

    def collapse_halfedge(self, halfedge, point=None, pull=True):
        """ Perform edge collapse.

        .. versionchanged:: 1.1.0

        Collapse `halfedge` into one of its vertices. The other vertex is
        marked as deleted.

        Parameters
        ----------
        halfedge : Halfedge
            Halfedge to be contracted.
        point : array_like, optional
            Coordinates of collapse location.
        pull : bool, optional
            If :obj:`True` `halfedge` is collapsed to its origin vertex,
            otherwise to its target.

        Returns
        -------
        Vertex
            Reference to the vertex that `halfedge` was collapsed to.

        Warnings
        --------
        The caller is responsible to check the collapsibility of an edge
        before using this method. Trying to collapse a non-collapsible edge
        leads to undefined behavior and is likely to break the halfedge
        data structure.
        """

        # def _prepare_loop(h):
        #     # The length of a face defining loop of halfedges. For a
        #     # boundary halfedge this is the length of the boundary.
        #     loop_len = h._compute_loop_len()

        #     # If the face to the left is a triangle it will disappear
        #     # during the halfedge collapse operation.
        #     if loop_len == 3:
        #         # There has to be a face, otherwise the edge cannot be
        #         # collapsed because of topological problems.
        #         h._face._deleted = True

        #         # The vertex opposite the halfedge. Ensure its outgoing
        #         # halfedge is valid after the collapse.
        #         v = h._next._target
        #         v._halfedge = h._next._pair

        #         # Remove halfedges of the interior edge loop from the
        #         # halfedge container.
        #         self._pop_halfedge(h._prev)
        #         self._pop_halfedge(h._next)

        #     # Remove halfedge from halfedge dictionary. Sets its status
        #     # to deleted.
        #     self._pop_halfedge(h)

        #     # Lazy property management. This could go inside an else
        #     # block (no effect for triangular faces).
        #     if h._face is not None:
        #         h._face._valence = None

        #     return loop_len

        # def _glue(h):
        #     # Glue previous and next halfedge of h, removing the triangle
        #     # left of h.
        #     h._prev._pair._pair = h._next._pair
        #     h._next._pair._pair = h._prev._pair

        def prepare_loop(h):
            # Take care of the face (if any) to the left of h. If this is a
            # triangle it gets deleted. In the process some of its halfedges
            # are glued.
            if h.face is not None:
                # If the face to the left is a triangle it will disappear
                # during the halfedge collapse operation.
                if len(h.face) == 3:
                    # The vertex opposite the halfedge. Ensure its outgoing
                    # halfedge is valid after the collapse.
                    h.next.target._halfedge = h.next.pair
                    h.face._deleted = True

                    # Glue previous and next halfedge of h, combinatorially
                    # removing the triangle left of h.
                    h.prev.pair._pair = h.next.pair
                    h.next.pair._pair = h.prev.pair

                    # Remove halfedges of the interior edge loop from the
                    # halfedge container. This marks them as deleted.
                    self._pop_halfedge(h.prev)
                    self._pop_halfedge(h.next)
                else:
                    # There is a face but it is of valence greater than three.
                    # Valence of this face is reduced by one by skipping h in
                    # the face defining loop of halfedges.
                    h.prev._next = h.next
                    h.next._prev = h.prev

                # Lazy property management. This could go inside an else
                # block (no effect for triangular faces).
                h.face._valence = None
            else:
                # There is no face to the left. Skip the halfedge h in the
                # boundary defining loop of halfedges. If this loop has only
                # three halfedges with run into a topological problem. The
                # halfedge is not collapsible in this case!
                h.prev._next = h.next
                h.next._prev = h.prev

            # Remove halfedge from the halfedge dictionary. This also sets
            # its status to deleted.
            self._pop_halfedge(h)

        # Early exit if halfedge cannot be collapsed. Return None value to
        # signal failure. Non-trivial collapsibility test has to be done
        # before calling this method.
        if halfedge.deleted:
            return None

        # Use the opposite, non-boundary halfedge and invert the collapse
        # direction.
        if halfedge.face is None:
            halfedge = halfedge.pair
            pull = not pull

        assert not halfedge.deleted
        assert halfedge.face is not None

        # lt_len = prepare_loop(halfedge)
        # rt_len = prepare_loop(halfedge._pair)

        # The edge spanned by halfedge is collapsed to the vertex u. The
        # vertex v becomes unused and can be marked as deleted.
        if pull:
            u = halfedge.origin
            v = halfedge.target

            # for h in v._hiter():
            #     if h is not halfedge._pair:
            #         if lt_len > 3 or h is not halfedge._next:
            #             self._set_origin(h, u)

            #         if rt_len > 3 or h._pair is not halfedge._pair._prev:
            #             self._set_target(h._pair, u)
        else:
            u = halfedge.target
            v = halfedge.origin

            # for h in v._hiter():
            #     if h is not halfedge:
            #         if lt_len > 3 or h._pair is not halfedge._prev:
            #             self._set_target(h._pair, u)

            #         if rt_len > 3 or h is not halfedge._pair._next:
            #             self._set_origin(h, u)

        u._halfedge = halfedge.prev.pair

        # Collect incident halfedges before making changes to the halfedge
        # attributes. Iterators will only work again after all such changes
        # are complete.
        halfedges = [(h, h.pair) for h in v._hiter()]

        prepare_loop(halfedge.pair)
        prepare_loop(halfedge)

        # If a halfedge starting at vertex v was marked as deleted by
        # prepare_loop(), its origin has to be set to u, analogously set u
        # as target for halfedges ending at v.
        for vw, wv in halfedges:
            if not vw._deleted:
                self._set_origin(vw, u)

            if not wv._deleted:
                self._set_target(wv, u)

        # u._halfedge = halfedge._prev._pair
        v._deleted = True

        # Now either glue two halfedges together to delete a neighboring
        # triangle or skip a halfedge if case of larger face valence.
        # if lt_len == 3:
        #     glue(halfedge)
        # else:
        #     halfedge._prev._next = halfedge._next
        #     halfedge._next._prev = halfedge._prev

        # if rt_len == 3:
        #     glue(halfedge._pair)
        # else:
        #     halfedge._pair._prev._next = halfedge._pair._next
        #     halfedge._pair._next._prev = halfedge._pair._prev

        # For consistency of the hds state, the set of outgoing halfedges
        # of v has to be empty, no matter if we mark it as deleted or not.
        assert not self._vhout[v]

        # Move vertex u to its new location. Can raise ValueError if point
        # could not be broadcast to the correct point shape.
        if point is not None:
            u.point = point

        return u

    def __collapse_halfedge(self, halfedge, point=None, pull=True):
        """
        """

        def prepare_left(h):

            if h.face is not None:
                if len(h.face) == 3:
                    prev = h.prev
                    pair = h.next.pair

                    h.face._valence = None
                    h.face._deleted = True
                    h.next.target._halfedge = prev

                    prev._prev = pair.prev
                    prev._next = pair.next
                    prev._face = pair.face
                    prev.face._halfedge = prev

                    pair.prev._next = prev
                    pair.next._prev = prev

                    self._pop_halfedge(h)
                    self._pop_halfedge(pair.pair)
                    self._pop_halfedge(pair)
                else:
                    h.face._valence = None
                    h.prev._next = h.next
                    h.next._prev = h.prev
            else:
                h.prev._next = h.next
                h.next._prev = h.prev

        def prepare_right(h):

            if h._face is not None:
                if len(h.face) == 3:
                    next = h.next
                    pair = h.prev.pair

                    h.face._deleted = True
                    h.face._valence = None
                    h.next.target._halfedge = next.pair

                    next._next = pair.next
                    next._prev = pair.prev
                    next._face = pair.face
                    next.face._halfedge = next

                    pair.next._prev = next
                    pair.prev._next = next

                    self._pop_halfedge(h)
                    self._pop_halfedge(pair.pair)
                    self._pop_halfedge(pair)
                else:
                    h.face._valence = None
                    h.prev._next = h.next
                    h.next._prev = h.prev
            else:
                    h.prev._next = h.next
                    h.next._prev = h.prev

        # Early exit if halfedge cannot be collapsed. Return None value to
        # signal failure.
        if halfedge.deleted:
            assert halfedge not in self.halfedges.values()
            return None

        # Does not work for boundary edges... lots of special cases are not
        # handled correctly.
        assert halfedge.face is not None

        # Use the opposite, non-boundary halfedge and invert the collapse
        # direction.
        if halfedge.face is None:
            halfedge = halfedge.pair
            pull = not pull

        assert not halfedge.deleted
        assert halfedge.face is not None

        # The edge spanned by halfedge is collapsed to the vertex u. The
        # vertex v becomes unused and can be marked as deleted.
        if pull:
            u = halfedge.origin
            u._halfedge = halfedge.prev.pair

            v = halfedge.target
            halfedges = [h for h in v._hiter()]

            prepare_right(halfedge.pair)
            prepare_left(halfedge)
        else:
            u = halfedge.target
            u._halfedge = halfedge.next

            v = halfedge.origin
            halfedges = [h for h in v._hiter()]

            prepare_left(halfedge.pair)
            prepare_right(halfedge)

        for h in halfedges:
            if not h.deleted:
                self._set_origin(h, u)
                self._set_target(h.pair, u)

        v._deleted = True

        # For consistency of the hds state, the set of outgoing halfedges
        # of v has to be empty, no matter if we mark it as deleted or not.
        assert not self._vhout[v]

        # Move vertex u to its new location. Can raise ValueError if point
        # could not be broadcast to the correct point shape.
        if point is not None:
            u.point = point

        return u

    def flip_halfedge(self, halfedge, *, check=True):
        """ Flip halfedge.

        Only halfedges incident to triangular faces can be flipped.

        Parameters
        ----------
        halfedge : Halfedge
            The halfedge to be flipped.
        check : bool, optional
            Pass :obj:`False` to skip flippability test.

        Returns
        -------
        Halfedge
            The halfedge resulting from the edge flip or :obj:`None` in
            case of failure (the latter behavior requires ``check=True``).

        Notes
        -----
        It is assumed that the applicability of an edge flip has been checked
        explicitly via :attr:`~Halfedge.flippable` when skipping the test.
        Unchecked edge flipping results in undefined behavior.
        """
        # Improvement: geometric degeneracy check for flipped triangles.
        # Use a vertex normal vector field to identifiy orientation flips.
        # Such a check could be done here or in the flippable property of
        # a halfedge.
        if halfedge._deleted or (check and not halfedge.flippable):
            return None

        v = halfedge._next._target
        w = halfedge._pair._next._target

        # This is an extra test layer. The flippable method of a halfedge
        # should have flagged such an edge as non-flippable.
        if (v, w) in self._halfs:
            return None

        origin = halfedge._origin
        target = halfedge._target

        a, b = halfedge._next, halfedge._prev
        c, d = halfedge._pair._next, halfedge._pair._prev

        # Unconditional re-assignment of halfedge attributes. This is not
        # always necessary and could be turned in a conditional assignment.
        origin._halfedge = c
        target._halfedge = a

        self._set_vertices(halfedge, w, v)
        self._set_vertices(halfedge._pair, v, w)

        halfedge._next, halfedge._prev = b, c
        halfedge._pair._next, halfedge._pair._prev = d, a

        a._next, a._prev = halfedge._pair, d
        d._next, d._prev = a, halfedge._pair

        b._next, b._prev = c, halfedge
        c._next, c._prev = halfedge, b

        a._face = halfedge._pair._face
        c._face = halfedge._face

        halfedge._face._halfedge = halfedge
        halfedge._pair._face._halfedge = halfedge._pair

        return halfedge

    def insert_halfedge(self, face, origin, target):
        """ Insert face diagonal.

        Splits `face` into two polygonal parts.

        Parameters
        ----------
        face : Face
            Polygonal face of a mesh.
        origin : Vertex
            Origin vertex, incident with `face`.
        target : Vertex
            Target vertex, incident with `face` and
            different from `origin`.

        Raises
        ------
        ValueError
            In case of invalid input.
        NonManifoldError
            If something goes wrong.

        Returns
        -------
        Halfedge
            The newly inserted halfedge. The face to its left is equal
            to `face`.

        Notes
        -----
        This method cannot be used to split off parts of a mesh's
        boundary. Use :meth:`~Mesh.add_face` for that.
        """
        if origin not in face:
            msg = f'origin vertex {origin} is no vertex of {face}'
            raise ValueError(msg)

        if target not in face:
            msg = f'target vertex {target} is no vertex of {face}'
            raise ValueError(msg)

        if (origin, target) in self._halfs:
            msg = f'halfedge ({origin}, {target}) already exists'
            raise NonManifoldError(msg)

        if origin is target:
            msg = 'halfedge vertices have to be different'
            raise NonManifoldError(msg)

        # Create and add two new halfedges to the halfedge container.
        # This will establish the halfedges pair pointers.
        h = self._add_halfedge(origin, target)
        hbar = self._add_halfedge(target, origin)

        # Find the next and previous halfedges of h and hbar among the
        # existing halfeges of face.
        h_next = next(h for h in face._hiter() if h.origin is target)
        hbar_next = next(h for h in face._hiter() if h.origin is origin)

        hbar_prev = h_next._prev
        h_prev = hbar_next._prev

        # Take care of the face to the left of h. This face keeps its
        # identifier. A new face is create to the right of it.
        h._next = h_next
        h_next._prev = h
        h._prev = h_prev
        h_prev._next = h
        h._face = face

        face._halfedge = h
        face._valence = None

        # Take care of the face to the right of h. This is a new face that
        # takes over some of the existing halfedges of the original face.
        fbar = Face(len(self._faces))
        fbar._halfedge = hbar

        self._faces.append(fbar)
        self._add_attr_values(fbar, *self._fattr)

        hbar._next = hbar_next
        hbar_next._prev = hbar
        hbar._prev = hbar_prev
        hbar_prev._next = hbar

        # The halfedge loop around the new face has been established. Set
        # the face attribute of each halfedge in this loop to fbar.
        while True:
            hbar._face = fbar
            hbar = hbar._next

            if fbar._halfedge is hbar:
                break

        return h

    def split_halfedge(self, halfedge, point=None, triangulate=True):
        """ Split halfedge.

        Subdivides `halfedge` by inserting a new vertex at location
        `point`. The resulting polygonal faces to the left and right of
        the subdivided edge are triangulated on request.

        Parameters
        ----------
        halfedge : Halfedge
            Halfedge to split.
        point : array_like, optional
            Coordinates of the new vertex. By default
            :attr:`~Halfedge.midpoint` of `halfedge` is used.
        triangulate : bool, optional
            Triangle fan like triangulation of neighboring faces.

        Returns
        -------
        Vertex
            The newly inserted vertex.

        Notes
        -----
        Combinatorially, the halfedges resulting from the split can be
        accessed as ``halfedge`` and ``halfedge.next`` when this method
        terminates. Note that ``halfedge.pair`` references a different
        halfedge after the split.
        """
        assert not halfedge._deleted

        # Take the edge midpoint as vertex location if none is given.
        if point is None:
            point = halfedge.midpoint

        # Get the original endpoints of the halfedge. Add the new point
        # as a vertex of the mesh ...
        u = halfedge._origin
        v = self.add_vertex(point)
        w = halfedge._target

        h = self._add_halfedge(v, w)
        h._face = halfedge._face
        h._pair = halfedge._pair
        h._prev = halfedge
        h._next = halfedge._next
        h._next._prev = h

        if h._face is not None:
            h._face._valence = None

        v._halfedge = h

        hh = self._add_halfedge(v, u)
        hh._face = halfedge._pair._face
        hh._pair = halfedge
        hh._prev = halfedge._pair
        hh._next = halfedge._pair._next
        hh._next._prev = hh

        if hh._face is not None:
            hh._face._valence = None

        # ... this change has to be reflected in the halfedge dictionary
        # by reinserting them with a new key.
        del self._halfs[u, w]
        del self._halfs[w, u]

        self._halfs[u, v] = halfedge
        self._halfs[w, v] = halfedge._pair

        # Take care of the combinatorial attributes of halfedge and its
        # pair. Since one of their endpoints changed.
        halfedge._pair._pair = h
        halfedge._pair._target = v
        halfedge._pair._next = hh

        halfedge._pair = hh
        halfedge._target = v
        halfedge._next = h

        # The split has resulted in polygonal faces to left and right of
        # halfedge. On request, these faces are triangulated.
        if triangulate:
            self._fan_triangulation(h)
            self._fan_triangulation(hh)

        return v

    def _add_attr_values(self, item, *args, **kwargs):
        """ Add attribute values.

        Extend data block by a value provided as keyword argument or by
        the default value of the data block.

        Parameters
        ----------
        item : Vertex or Halfedge or Face
            Mesh item instance
        *args : list
            List of data block descriptors.
        **kwargs : dict
            Dictionary of attribute names and values.
        """
        for name, attr, default in args:
            data = getattr(self, name)
            value = kwargs.get(attr, default)

            if isinstance(data, list):
                data.append(value)
            elif isinstance(data, dict):
                data[item] = value
            elif isinstance(data, np.ndarray):
                shape = data.shape

                # In-place resizing of arrays is likely to be deprecated in
                # a future NumPy release.
                # data.resize((shape[0]+1, *shape[1:]), refcheck=False)

                # Be aware of broadcasting! Even if shapes don't match the
                # assignment to data[-1] works if shapes can be broadcast!
                data = np.resize(data, (shape[0]+1, *shape[1:]))
                data[-1] = value

                setattr(self, name, data)
            else:
                raise TypeError(
                    f"data block has invalid type '{type(data).__name__}'")

    def _add_halfedge(self, v, w, **kwargs):
        """ Create and add new halfedge.

        Generate new halfedge and take care of its :attr:`~Halfedge.origin`,
        :attr:`~Halfedge.target`, and :attr:`~Halfedge.pair` attributes. The
        :attr:`~Halfedge.next`, :attr:`~Halfedge.prev`, and
        :attr:`~Halfedge.face` attributes retain their default :obj:`None`
        values.

        Parameters
        ----------
        v : Vertex
            Origin vertex of the halfedge.
        w : Vertex
            Target vertex of the halfedge
        **kwargs
            Attribute name and value pairs.

        Raises
        ------
        NonManifoldError
            If there are topological issues adding the halfedge.
        TypeError
            If managed attributes could not be set.

        Returns
        -------
        Halfedge
            Halfedge pointing from `v` to `w`.

        Notes
        -----
        If the opposite halfedge is already mapped, its :attr:`~Halfedge.pair`
        attribute is set accordingly. This is an internal helper function for
        face creation.
        """
        # Need instances of the Vertex class, not integers. Vertices have
        # to belong to the mesh instance.
        assert isinstance(v, Vertex) and v._mesh is self
        assert isinstance(w, Vertex) and w._mesh is self

        # This edge is topologically degenerate if the origin and target
        # vertex coincide. Not to be confused with geometrically degenerate
        # if the vertex locations coincide.
        if v is w:
            msg = f'topologically degenerate edge ({v._idx}, {w._idx})'
            raise NonManifoldError(msg)

        # In case we are re-using previously deleted vertices. The set of
        # outgoing halfedges has to be empty.
        assert not v._deleted or not self._vhout[v]
        assert not w._deleted or not self._vhout[w]

        try:
            # If the edge (v, w) is already mapped we have a topological
            # problem unless it is mapped as a boundary halfedge.
            h = self._halfs[v, w]

            if h._face is not None:
                msg = f'edge ({v._idx}, {w._idx}) is non-manifold'
                raise NonManifoldError(msg)
        except KeyError:
            # The edge is not mapped yet. Create it and set its pair
            # pointer if the pair has been mapped.
            h = Halfedge(v, w)
            h._pair = self._halfs.get((w, v), None)

            # If the pair is mapped, also set its pair pointer to the
            # newly created halfedge.
            if h._pair is not None:
                h._pair._pair = h

            # Insert h into the dictionary of all halfedges and add it
            # to the set of outgoing halfedges of its origin vertex.
            self._halfs[v, w] = h
            self._vhout[v].add(h)
            self._add_attr_values(h, *self._hattr, **kwargs)

            # Attributes that are not managed via a corresponding mesh
            # data block become ordinary halfedge instance attributes.
            for key, value in kwargs.items():
                # This calls the setter method of a property with the name
                # 'key' if it exists (guard with if-condition to prevent
                # setting the value of managed attributes again).
                setattr(h, key, value)

        v._deleted = False
        w._deleted = False

        return h

    def _pop_halfedge(self, h):
        """ Remove halfedge from halfedge container.

        Called as a helper function whenever a halfedge is deleted during
        topological mesh modification. By design, a valid halfedge structure
        **never** contains deleted halfedges in its halfedge dictionary.

        Parameters
        ----------
        h : Halfedge
            The halfedge to be removed.

        Raises
        ------
        KeyError
            If the halfedge could not be removed. This indicates a corrupted
            halfedge data structure or erroneous code, e.g. trying to remove
            a halfedge twice.

        Notes
        -----
        Combinatorial halfedge attributes are neither invalidated nor changed
        in any way by this method.
        """
        assert not h._deleted

        v = h._origin
        w = h._target

        assert self._halfs[v, w] is h

        # Remove the halfedge from the dictionary that holds all halfedges.
        # Also remove it from the set of outgoing halfedges of its origin.
        # The latter will raise KeyError is not a member of this set. Note
        # that .discard() would not raise an exception in this case.
        del self._halfs[v, w]
        self._vhout[v].remove(h)

        # In case there are external references to this halfedge we set its
        # deleted flag. In this way user code can check if a halfedge is
        # still valid without searching through the halfedge container.
        h._deleted = True

    def _push_halfedge(self, h):
        """ Add halfedge to halfedge container.

        (Re)insert existing halfedge into the dictionary of all halfedges.
        This method should only be applied to halfedges that have previously
        been removed by :meth:`_pop_halfedge`.

        Parameters
        ----------
        h : Halfedge
            Halfedge to be re-inserted.
        """
        assert h._deleted

        # Assumes that h has been removed by _pop_halfedge(). Undo all the
        # changes that were made in said function.
        v = h._origin
        w = h._target

        assert (v, w) not in self._halfs
        assert h not in self._vhout[v]

        self._halfs[v, w] = h
        self._vhout[v].add(h)

        h._deleted = False

    def _set_origin(self, h, v):
        """ Set halfedge origin vertex.

        In-place connectivity modification.

        Parameters
        ----------
        h : Halfedge
            Valid halfedge of a mesh, i.e., `h` may not be marked as
            deleted.
        v : Vertex
            New origin vertex. Has to be different from both vertices
            of `h`.
        """
        assert not h._deleted
        assert not v._deleted

        u = h._origin
        w = h._target

        assert v is not w
        assert h not in self._vhout[v]
        assert (v, w) not in self._halfs

        h._origin = v

        self._vhout[u].remove(h)
        self._vhout[v].add(h)

        del self._halfs[u, w]
        self._halfs[v, w] = h

    def _set_target(self, h, v):
        """ Set halfedge target vertex.

        In-place connectivity modification.

        Parameters
        ----------
        h : Halfedge
            Valid halfedge of a mesh, i.e., `h` may not be marked as
            deleted.
        v : Vertex
            New target vertex. Has to be different from both vertices
            of `h`.
        """
        assert not h._deleted
        assert not v._deleted

        u = h._origin
        w = h._target

        assert v is not u
        assert (u, v) not in self._halfs

        h._target = v

        del self._halfs[u, w]
        self._halfs[u, v] = h

    def _set_vertices(self, h, v, w):
        """ Set halfedge vertices.

        In-place connectivity modification. No halfedge attributes except
        :attr:`~Halfedge.origin` and :attr:`~Halfedge.target` are changed.

        Parameters
        ----------
        h : Halfedge
            Halfedge of a mesh, not marked as deleted.
        v : Vertex
            Halfedge origin vertex.
        w : Vertex
            Halfedge target vertex, different from `v`.
        """
        assert v is not w

        self._pop_halfedge(h)

        h._origin = v
        h._target = w

        self._push_halfedge(h)

    def _fan_triangulation(self, halfedge):
        """ Triangulate face with triangle fan.

        The faces of the triangle fan can be traversed with a simple
        loop:

        .. code-block:: python

            stop =
            h = halfedge

            while h is not stop:
                f = h.face
                h = h.prev.pair


        Parameters
        ----------
        halfedge : Halfedge
            Origin of `halfedge` defines the apex of the fan.

        Returns
        -------
        Halfedge
            Fan delimiting halfedge, equal to ``halfedge.prev.pair``
            before triangulation.
        """
        if halfedge._face is None:
            return

        v = halfedge._origin
        f = halfedge._face
        h = halfedge._next

        # Need to copy that value before it gets changed by the
        # edge insertion method.
        stop_here = halfedge._prev._prev

        while h is not stop_here:
            h = self.insert_halfedge(f, v, h._target)
            h = h._next

    def _clone_connectivity_from(self, other):
        """ Clone mesh connnectivity.

        Generates shallow copies of user defined vertex, halfedge, and face
        attributes.

        Parameters
        ----------
        other : Mesh
            Template mesh connectivity.

        Returns
        -------
        vmap, hmap, fmap : dict
            The returned dictionaries map mesh items of `other` to the
            corresponding mesh items of `self`.
        """
        if self is other:
            raise ValueError("recursion on self")

        # Replace vertex and face containers with shallow copies of vertices
        # and faces of the template mesh.
        verts = [copy(v) for v in other._verts]
        faces = [copy(f) for f in other._faces]

        halfs = dict()
        vhout = dict()

        # Maps that assign each item of the template mesh the corresponding
        # item of the cloned mesh.
        vmap = {id(v): w for v, w in zip(other._verts, verts)}
        fmap = {id(f): g for f, g in zip(other._faces, faces)}
        hmap = dict()

        # Clone halfedges. Need cloned vertices to generate halfedges. As a
        # sanity check: halfedges should never be marked as deleted.
        for (v, w), h in other._halfs.items():
            assert not h._deleted

            v_new = vmap[id(v)]
            w_new = vmap[id(w)]
            h_new = copy(h)

            hmap[id(h)] = h_new
            halfs[v_new, w_new] = h_new

        # Set halfedge attribute of cloned vertices. Since this loops over
        # all cloned vertices we can also set their mesh attribute.
        for v in other._verts:
            v_new = vmap[id(v)]
            v_new._mesh = self
            v_new._halfedge = (hmap[id(v._halfedge)]
                               if v._halfedge is not None else None)

            vhout[v_new] = set()

            for h in other._vhout[v]:
                vhout[v_new].add(hmap[id(h)])

        # Copy face attributes. Only one pass needed, requires valid halfedge
        # map.
        for f in other._faces:
            f_new = fmap[id(f)]
            f_new._halfedge = (hmap[id(f._halfedge)]
                               if f._halfedge is not None else None)

        # Set remaining attributes of cloned halfedges with the help of the
        # face and halfedge maps.
        for h in other._halfs.values():
            h_new = hmap[id(h)]

            h_new._origin = vmap[id(h._origin)]
            h_new._target = vmap[id(h._target)]

            h_new._next = hmap[id(h._next)]
            h_new._prev = hmap[id(h._prev)]
            h_new._pair = hmap[id(h._pair)]
            h_new._face = fmap[id(h._face)] if h._face is not None else None

        self._verts = verts
        self._halfs = halfs
        self._faces = faces
        self._vhout = vhout

        return vmap, hmap, fmap

    def _check(self, contains_test=False):
        """ Perform sanity checks.
        """
        for v, halfs in self._vhout.items():
            if not halfs:
                assert v._deleted or v._halfedge is None

            for h in halfs:
                assert h in self._halfs.values()
                assert h._origin is v

        for (v, w), h in self._halfs.items():
            assert h._origin is v
            assert h._target is w
            assert h._pair in self._halfs.values()
            assert h in self._vhout[v]

            h._check(contains_test)

        for v in self._verts:
            assert self._verts[v._idx] is v

            if v._deleted:
                assert not self._vhout[v]
            else:
                if v._halfedge is None:
                    assert not self._vhout[v]
                else:
                    assert v._halfedge in self._vhout[v]
                    assert v._halfedge in self._halfs.values()

            v._check(contains_test)

        for f in self._faces:
            assert self._faces[f._idx] is f

            if not f._deleted:
                assert f._halfedge in self._halfs.values()

            f._check(contains_test)

        for private_name, _, _ in self._vattr:
            assert len(getattr(self, private_name)) == len(self._verts)

        for private_name, _, _ in self._hattr:
            assert len(getattr(self, private_name)) == len(self._halfs)

        for private_name, _, _ in self._fattr:
            assert len(getattr(self, private_name)) == len(self._faces)

    def _viter(self):
        """ Generator expression skipping deleted vertices.
        """
        return (v for v in self._verts if not v._deleted)

    def _viter_frozen(self):
        """ Generator expression skipping deleted vertices.
        """
        return iter(list(self._viter()))

    def _fiter(self):
        """ Generator expression skipping deleted faces.
        """
        return (f for f in self._faces if not f._deleted)

    def _fiter_frozen(self):
        """ Generator expression skipping deleted faces.
        """
        return iter(list(self._fiter()))

    def _hiter(self):
        """ Generator expression.
        """
        return iter(self._halfs.values())

    def _hiter_frozen(self):
        """ Generator expression.
        """
        return iter(list(self._halfs.values()))

    def _eiter(self):
        """ Generator expression.
        """
        return (h for h in self._halfs.values()
                if h._origin._idx < h._target._idx)

    def _eiter_frozen(self):
        """ Generator expression.
        """
        return iter(list(self._eiter()))


class Vertex:
    """ Vertex base class.

    Vertices are considered as abstract topological entities. Vertex
    coordinates are assigned when a vertex becomes part of a mesh. Its
    coordinates can then be accessed via the :attr:`point` property .

    Parameters
    ----------
    index : int
        Vertex index.
    parent : Mesh, optional
        The parent mesh object.

    Notes
    -----
    In addition to :attr:`index`, implementations of the special functions
    :meth:`~object.__int__` and :meth:`~object.__index__` are provided.
    The latter makes it possible to use vertex instances as list indices.
    """

    def __init__(self, index, parent=None):
        # Initialize combinatorial/topological attributes.
        self._idx = index
        self._mesh = parent
        self._halfedge = None

        # Initialize internal state attributes.
        self._deleted = False

    def __repr__(self):
        return f'Vertex({self._idx})'

    def __str__(self):
        try:
            point = self.point
        except AttributeError:
            point = '[None]'

        return f'v {self._idx} {point}'

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]

        print(f"__deepcopy__ of {self!r} triggers "
              f"__deepcopy__ of mesh {self._mesh.name}")

        deepcopy(self._mesh, memo)
        return memo[id(self)]

    def __index__(self):
        """ Vertex index.

        Vertices can be used directly as list and array indices, i.e.,
        one can write ``some_list[v]`` instead of the slightly longer
        ``some_list[v.index]`` expression.

        Returns
        -------
        int
            Vertex index.
        """
        return self._idx

    def __int__(self):
        """ Vertex index.

        The expression ``int(v)`` is equivalent to ``v.index``.

        Returns
        -------
        int
            Vertex index.
        """
        return self._idx

    # def __lt__(self, other):
    #     return id(self) < id(other)
    #     # return int(self) < int(other)

    def __bool__(self):
        return True

    def __array__(self, dtype=None, copy=None):
        """ Experimental NumPy support.

        There has been a change in the signature of __array__ from
        NumPy version 1.26 to 2.0 (the signature used here).

        Parameters
        ----------
        dtype : data-type, optional
            The desired data type for the array.
        copy : bool, optional
            If :obj:`True` then the array data is copied. If :obj:`None`,
            a copy will only be made if necessary. For :obj:`False` it
            raises a :class:`ValueError` if a copy cannot be avoided.

        Raises
        ------
        ValueError
            If `copy` evaluates to :obj:`False` and a copy cannot be
            avoided.

        Returns
        -------
        ndarray
            Array of vertex coordinates.

        Notes
        -----
        If no copy is requested (or implied by data type conversion) the
        returned value is a view of the mesh's vertex coordinate array.
        """
        return np.array(
            self._mesh._points[self._idx], dtype=dtype, copy=copy)

    @property
    def index(self):
        """ Vertex index.

        Position of the vertex in the list :attr:`~Mesh.vertices` of all
        mesh vertices.
        """
        return self._idx

    @property
    def point(self):
        """ Vertex coordinates.

        Read and write access to vertex coordinates. This is a view (a
        row) of the vertex coordinate array. Requires a valid parent mesh.

        Notes
        -----
        This attribute can be set from any :term:`array_like` vertex
        coordinate representation. Coordinates are assigned to the
        corresponding row of the parent mesh's coordinate array. In
        particular, NumPy's :term:`broadcast` rules apply.
        """
        return self._mesh._points[self._idx]

    @point.setter
    def point(self, value):
        self._mesh._points[self._idx] = value

    # @property
    # def flags(self):
    #     """ Vertex flags.

    #     Read and write access to vertex flags.

    #     :type: VertexFlag
    #     """
    #     return self._flags

    # @flags.setter
    # def flags(self, value):
    #     self._flags = value

    @property
    def halfedge(self):
        """ Outward pointing halfedge.

        A halfedge that starts at the vertex or :obj:`None` for isolated
        vertices.
        """
        assert not self._deleted
        return self._halfedge

    @property
    def degree(self):
        """ Vertex degree.

        The number of adjacent vertices, equivalent to the number of
        incident edges -- also called the valence of a vertex.
        """
        assert not self._deleted
        assert self._manifold
        assert len(self._mesh._vhout[self]) == self._compute_degree()
        return len(self._mesh._vhout[self])

    @property
    def deleted(self):
        """ Internal state.

        Topological mesh modification (e.g., edge conctractions) render
        vertices as deleted when they do no longer contribute to a mesh's
        combinatorics.

        Notes
        -----
        Calling :meth:`~Mesh.clean` removes all deleted vertices from the
        vertex container of a mesh.
        """
        return self._deleted

    @property
    def boundary(self):
        """ Topological state.

        A vertex is defined to be a boundary vertex if it is incident to
        a boundary halfedge. In particular, isolated vertices are not
        classified as boundary vertices!
        """
        assert not self._deleted
        return any(h.boundary for h in self._hiter())

    @property
    def isolated(self):
        """ Topological state.

        A vertex is isolated if its :attr:`~Vertex.halfedge` attribute
        holds a :obj:`None` value. Topologically, isolated vertices are
        not linked to any other mesh items and form their own connected
        component.

        Notes
        -----
        Isolated vertices are treated as manifold vertices. Their
        presence does not influence the halfedge data structure
        functionality negatively.
        """
        assert not self._deleted

        h = self._halfedge
        vhout = self._mesh._vhout[self]

        # If h is set it has to be a member of vhout. In particular this
        # imples that vhout is not empty if h is set.
        assert h is None or h in vhout

        # If h is not set the set vhout has to be empty.
        assert h is not None or not vhout

        return self._halfedge is None

    @property
    def _manifold(self):
        """ Topological state.

        Isolated vertices are considered manifold vertices as they
        don't break the halfedge structure.
        """
        assert not self._deleted

        # We cannot rely on self.halfedge since this allows us only to
        # visit one fan of triangles attached to the vertex. The point
        # is to find out if there is more than one such triangle fan.
        halfs = self._mesh._vhout[self]

        if not halfs:                       # isolated vertex is fine
            return True

        # There should be either one closed triangle fan or one open
        # triangle fan attached. There can never be more than two None
        # faces in such a triangle fan (in case of a boundary vertex).
        faces = [h.face for h in halfs] + [h.pair.face for h in halfs]
        count = faces.count(None)

        if count == 0 or count == 2:
            # Interior vertex: faces has to form a single closed fan of
            # triangles. Boundary vertex: single open fan of triangles.
            fmap = {h.face: h.pair.face for h in halfs}
            loop = [faces[0]] if count == 0 else [None]

            while fmap:
                # Want to see the KeyError, this should never happen
                # and indicates unexpected behavior.
                loop.append(fmap.pop(loop[-1]))

                if loop[0] is loop[-1]:
                    break

            # Everything is fine if we reach this point and the loop has
            # closed while fmap was exhausted.
            if loop[0] is loop[-1] and not fmap:
                return True

        return False

    def _compute_degree(self):
        """ Vertex degree.

        Compute vertex degree in the canonical way. Only applicable
        to manifold vertices.

        Returns
        -------
        int
            Vertex degree.

        Notes
        -----
        This is an internal function only used for debugging. To access
        the vertex degree always use :attr:`degree`.
        """
        # Dangling vertices, i.e., endpoints of dangling edges are the
        # only vertices with degree 1. A vertex should only be in this
        # transitional state during mesh construction (or modification).
        return sum(1 for _ in self._viter())

    def _check(self, contains_test):
        """ Perform sanity checks.

        Parameters
        ----------
        contains_test : bool
            Enable time consuming ``__contains__()`` tests.
        """
        if not self._deleted:
            if self._halfedge is not None:
                assert not self._halfedge._deleted
                assert self._halfedge._origin is self
                assert self.degree == self._compute_degree()

                if self._halfedge._face is not None:
                    assert not self._halfedge._face._deleted

                    if contains_test:
                        assert self in self._halfedge._face

    def _invalidate(self):
        """ Reset all combinatorial attributes.

        Invalidate should be called as a last step in garbage collection
        when removed from the corresponding container object. This should
        make it easier to find bugs originating from using references to
        deleted objects.
        """
        assert self._deleted

        self._idx = None
        self._mesh = None
        self._halfedge = None

    def _viter(self):
        """ Adjacent vertex iterator.
        """
        assert not self._deleted
        h = self._halfedge

        if h is None:
            return

        while True:
            yield h._target
            h = h._prev._pair

            if h is self._halfedge:
                return

    def _fiter(self):
        """ Incident face iterator.
        """
        assert not self._deleted
        h = self._halfedge

        if h is None:
            return

        while True:
            if h._face is not None:
                yield h._face

            h = h._prev._pair

            if h is self._halfedge:
                return

    def _hiter(self):
        """ Incident halfedge iterator.
        """
        assert not self._deleted
        h = self._halfedge

        if h is None:
            return

        while True:
            yield h
            h = h._prev._pair

            if h is self._halfedge:
                return


class Halfedge:
    """ Halfedge base class.

    Halfedges store references to their vertices, the successor, predecessor,
    and twin halfedge as well as the incident face -- the face to its left.
    A closed loop of halfedges defines a face and its orientation. Successor
    and predecessor refer to the next and previous halfedge in such a loop.

    Parameters
    ----------
    origin, target : Vertex
        Origin and target vertex of the halfedge.

    Notes
    -----
    As halfedges are stored in a dictionary and not in a list, they do not
    have a canonical index value but a key that is formed by the pair of
    origin and target vertex.
    """

    def __init__(self, origin, target):
        self._origin = origin
        self._target = target

        self._next = None
        self._prev = None
        self._pair = None
        self._face = None

        self._deleted = False

    def __call__(self, value):
        return Halfedge._cantor_inverse(value)

    def __repr__(self):
        return f'Halfedge({repr(self._origin)}, {repr(self._target)})'

    def __str__(self):
        return f'h ({self._origin._idx}, {self._target._idx})'

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]

        print(f"__deepcopy of {self!r} triggers "
              f"__deepcopy of mesh {self._origin._mesh.name}")

        deepcopy(self._origin._mesh, memo)
        return memo[id(self)]

    def __int__(self):
        # Diagonal counting to map (i, j) to a single integer (aka Cantor
        # pairing function).
        i = int(self.origin)
        j = int(self.target)

        return i + (((j+i)*(j+i+1)) // 2)

    def __bool__(self):
        return True

    # def __array__(self, dtype=None, copy=None):
    #     """ Experimental NumPy support.

    #     There has been a change in the signature of __array__ from
    #     NumPy version 1.26 to 2.0 (the signature used here).

    #     Parameters
    #     ----------
    #     dtype : data-type, optional
    #         The desired data type for the array.
    #     copy : bool, optional
    #         If :obj:`True` then the array data is copied. If :obj:`None`,
    #         a copy will only be made if necessary. For :obj:`False` it
    #         raises a :class:`ValueError` if a copy cannot be avoided.

    #     Raises
    #     ------
    #     ValueError
    #         If `copy` evaluates to :obj:`False` and a copy cannot be
    #         avoided.

    #     Returns
    #     -------
    #     ndarray
    #         Coordinates of halfedge direction vector.
    #     """
    #     return self.vector

    def __contains__(self, vertex):
        """ Incidence test.

        Parameters
        ----------
        vertex : Vertex
            Vertex to be tested.

        Returns
        -------
        bool
            :obj:`True` if `vertex` is one of the halfedge's vertices.
        """
        # The functionality would still be there even if this method was
        # removed because __iter__ is defined.
        assert not self._deleted
        return (vertex is self._origin) or (vertex is self._target)

    def __iter__(self):
        """ Vertex iterator.

        Produces the origin and target vertex of a halfedge.

        Yields
        ------
        Vertex
            Next vertex.
        """
        yield self.origin
        yield self.target

    def __getitem__(self, index):
        """ Vertex access.

        Vertex access by relative index.

        Parameters
        ----------
        index : int
            Relative vertex index, either 0 or 1.

        Raises
        ------
        IndexError
            If `index` is out of bounds.

        Returns
        -------
        Vertex
            Origin or target vertex of a halfedge.
        """
        assert not self._deleted

        if index == 0:
            return self._origin
        elif index == 1:
            return self._target

        raise IndexError(f'index {index} out of range(0, 2)')

    @property
    def origin(self):
        """ Halfedge origin vertex.
        """
        assert not self._deleted
        return self._origin

    @property
    def target(self):
        """ Halfedge target vertex.
        """
        assert not self._deleted
        return self._target

    @property
    def vector(self):
        """ Halfedge direction vector.

        The vector ``target.point - origin.point``.
        """
        assert not self._deleted
        return self._target.point - self._origin.point

    @property
    def midpoint(self):
        """ Halfedge midpoint.

        The point ``0.5 * (origin.point + target.point)``.
        """
        assert not self._deleted
        return 0.5 * (self._origin.point + self._target.point)

    @property
    def next(self):
        """ Successor halfedge.

        Next halfedge in a face defining halfedge loop.
        """
        assert not self._deleted
        return self._next

    @property
    def prev(self):
        """ Predecessor halfedge.

        Previous halfedge in a face defining halfedge loop.
        """
        assert not self._deleted
        return self._prev

    @property
    def pair(self):
        """ Opposite halfedge.

        Halfedge pointing in the opposite direction.
        """
        assert not self._deleted
        return self._pair

    @property
    def face(self):
        """ Incident face.

        The face to left of the halfedge or :py:obj:`None` in case of
        a boundary halfedge.
        """
        assert not self._deleted
        return self._face

    # @property
    # def flags(self):
    #     """ Halfedge flags.

    #     Read and write access to halfedge flags.

    #     :type: HalfedgeFlag
    #     """
    #     return self._flags

    # @flags.setter
    # def flags(self, value):
    #     self._flags = value

    @property
    def deleted(self):
        """ Internal state.

        Topological mesh modification (e.g., edge conctractions) may
        render halfedges as deleted when they do no longer contribute
        to a mesh's combinatorics.

        Notes
        -----
        The halfedge dictionary :attr:`~Mesh.halfedges` of a mesh will
        never contain deleted halfedges.
        """
        return self._deleted

    @property
    def boundary(self):
        """ Topological state.

        A halfedge is called a boundary halfedge if its :attr:`face`
        attribute evaluates to :obj:`None`.
        """
        assert not self._deleted
        return self._face is None

    @property
    def _collapsible(self):
        """ Topological state.

        A edge joining non-boundary vertices of a triangle mesh is
        collapsible if the 1-ring vertex neighborhoods of :attr:`origin`
        and :attr:`target` vertex intersect in the two vertices opposite
        the query edge. The test tries to handle meshes with higher
        valence faces but may not always give a correct answer.

        Notes
        -----
        For technical reasons, boundary halfedges are always classified
        as non-collapsible.
        """

        def one_sided_check(h):
            assert h._face is not None
            assert h._pair._face is None

            if h._pair._compute_loop_len() == 3:
                # The adjacent boundary loop has only three faces.
                # Collapsing the halfedge would change the topology.
                return False

            if len(h._face) == 3:
                if v_neigh.intersection(w_neigh) == {h._next._target}:
                    return True

                return False

            return True

        # Test makes no sense for deleted halfedges, they are not part of
        # valid mesh combinatorics.
        if self._deleted or self._face is None:
            return False

        v = self._origin
        w = self._target

        # This should never be a problem for pure triangle meshes but can
        # happen for general polygonal meshes.
        v_faces = {x for x in v._fiter()} - {self._face, self._pair._face}
        w_faces = {x for x in w._fiter()} - {self._face, self._pair._face}

        if v_faces.intersection(w_faces):
            return False

        # Collect neighbors in a set to compute one-ring intersection.
        v_neigh = {x for x in v._viter() if x is not w}
        w_neigh = {x for x in w._viter() if x is not v}

        if self._face is None:
            return one_sided_check(self._pair)

        if self._pair._face is None:
            return one_sided_check(self)

        # Interior edge that connects boundaries is not collapsible.
        # Result would be a non-manifold mesh.
        if v.boundary and w.boundary:
            return False

        if len(self._face) == 3:
            p = self._next._target

            if len(self._pair._face) == 3:
                q = self._pair._next._target

                if p is q:
                    return False

                if v_neigh == w_neigh:
                    return False

                # Triangular faces to the left and right. One rings of
                # endpoints have to intersect in the vertices opposite
                # the query edge.
                if v_neigh.intersection(w_neigh) == {p, q}:
                    return True
            else:
                # Triangular face to the left and n-gon to the right.
                if v_neigh.intersection(w_neigh) == {p}:
                    return True
        else:
            # Triangular face to the right and n-gon to the left.
            if len(self._pair._face) == 3:
                q = self._pair._next._target

                if v_neigh.intersection(w_neigh) == {q}:
                    return True

            # There are n-gons to the left and to the right of the
            # query edge.
            return True

        return False

    @property
    def collapsible(self):
        """ Topological state.

        .. versionchanged:: 1.1.0

        An edge joining non-boundary vertices of a triangle mesh is
        collapsible if the 1-ring vertex neighborhoods of :attr:`origin`
        and :attr:`target` vertex intersect in the two vertices opposite
        the query edge, see [1]_ for more details.

        Notes
        -----
        The test tries to handle meshes with higher valence faces but may
        not always give a correct answer in this case.

        References
        ----------
        .. [1] Tamal K. Dey et al.: *Topology Preserving Edge Contraction*,
               ????.
        """
        # New version of _collapsible test that does not automatically
        # reject boundary edges as non-collapsible but uses the pair for
        # testing instead.

        def one_sided_check(h):
            assert h._face is not None
            assert h._pair._face is None

            if h._pair._compute_loop_len() == 3:
                # The adjacent boundary loop has only three faces.
                # Collapsing the halfedge would change the topology.
                return False

            if len(h._face) == 3:
                if v_neigh.intersection(w_neigh) == {h._next._target}:
                    return True

                return False

            return True

        # Test makes no sense for deleted halfedges, they are not part of
        # valid mesh combinatorics.
        if self._deleted:
            return False

        h = self._pair if self._face is None else self

        assert not h._deleted
        assert h._face is not None

        v = h._origin
        w = h._target

        # This should never be a problem for pure triangle meshes but can
        # happen for general polygonal meshes.
        v_faces = {x for x in v._fiter()} - {h._face, h._pair._face}
        w_faces = {x for x in w._fiter()} - {h._face, h._pair._face}

        if v_faces.intersection(w_faces):
            return False

        # Collect neighbors in a set to compute one-ring intersection.
        v_neigh = {x for x in v._viter() if x is not w}
        w_neigh = {x for x in w._viter() if x is not v}

        if h._pair._face is None:
            return one_sided_check(h)

        # Interior edge that connects boundaries is not collapsible.
        # Result would be a non-manifold mesh.
        if v.boundary and w.boundary:
            return False

        if len(h._face) == 3:
            p = h._next._target

            if len(h._pair._face) == 3:
                q = h._pair._next._target

                if p is q:
                    return False

                if v_neigh == w_neigh:
                    return False

                # Triangular faces to the left and right. One rings of
                # endpoints have to intersect in the vertices opposite
                # the query edge.
                if v_neigh.intersection(w_neigh) == {p, q}:
                    return True
            else:
                # Triangular face to the left and n-gon to the right.
                if v_neigh.intersection(w_neigh) == {p}:
                    return True
        else:
            # Triangular face to the right and n-gon to the left.
            if len(h._pair._face) == 3:
                q = h._pair._next._target

                if v_neigh.intersection(w_neigh) == {q}:
                    return True

            # There are n-gons to the left and to the right of the
            # query edge.
            return True

        return False

    @property
    def flippable(self):
        """ Topological state.

        A non-boundary edge of a triangle mesh can be flipped if the
        vertices opposite the edge are not adjacent.
        """
        if self._deleted or self._face is None or self._pair._face is None:
            return False

        # An interior edge can only be flipped if the incident faces are
        # triangles.
        if len(self._face) != 3 or len(self._pair._face) != 3:
            return False

        # The vertices opposite the query edge may not belong to the same
        # face. Happens if one of the edge's endpoints is of degree three.
        v = self._next._target
        w = self._pair._next._target

        # if (v, w) in self._origin._mesh._halfs:
        #     return False

        # return True
        return not any(w in f for f in v._fiter())

    @staticmethod
    def _cantor_inverse(k):
        # Inverse of Cantor pairing function, see .__int__().
        w = floor(0.5 * (sqrt(8*k + 1) - 1))
        i = k - ((w*(w+1)) // 2)

        return i, w - i

    def _compute_loop_len(self):
        """ Length of halfedge loop.

        Length of the closed halfedge loop starting at ``self``. For a
        boundary halfedge this is the length of the corresponding boundary
        curve.

        Returns
        -------
        int
            Length of halfedge loop.
        """
        assert not self._deleted

        loop_len = 0
        h = self

        while True:
            loop_len += 1
            h = h._next

            if h is self:
                return loop_len

    def _check(self, contains_test):
        """ Perform sanity checks.

        Parameters
        ----------
        contains_test : bool
            Enable time consuming ``__contains__()`` tests.
        """
        assert not self._deleted
        assert not self._pair._deleted
        assert not self._origin._deleted
        assert not self._target._deleted

        assert self._pair._pair is self
        assert self._pair._origin is self._target
        assert self._pair._target is self._origin

        assert self._next._prev is self
        assert self._next._origin is self._target
        assert self._next._pair._target is self._target

        assert self._prev._next is self
        assert self._prev._target is self._origin
        assert self._prev._pair._origin is self._origin

        if self._face is not None:
            assert not self._face._deleted

            if contains_test:
                assert self in self._face
                assert self._origin in self._face
                assert self._target in self._face

        assert not (self._face is None and self._pair._face is None)

    def _invalidate(self):
        """ Reset all combinatorial attributes.
        """
        assert self._deleted

        self._origin = None
        self._target = None

        self._pair = None
        self._next = None
        self._prev = None
        self._face = None

    def _fiter_lnk(self):
        """ Vertex-adjacent face iterator.
        """
        assert not self._deleted
        h = self

        while True:
            if h._face is not None:
                yield h._face

            h = h._prev._pair

            if h is self:
                break

        h = self._pair._prev._pair

        while h is not self._next:
            if h._face is not None:
                yield h._face

            h = h._prev._pair


class _Edge:

    def __init__(self, halfedge):
        self._halfedge = halfedge

    def __getitem__(self, index):
        """ Vertex access.
        """
        assert not self.deleted

        if index == 0:
            return self._halfedge._origin
        elif index == 1:
            return self._halfedge._target

        raise IndexError(f'index {index} out of range(0, 2)')

    @property
    def deleted(self):
        """ Internal state.
        """
        # The halfedges making up the edge should not have different
        # status. Such cases probably indicate a problem
        assert self._halfedge._deleted == self._halfedge._pair._deleted
        return self._halfedge._deleted

    @property
    def boundary(self):
        """ Topological state.
        """
        assert not self.deleted
        return self._halfedge.boundary or self._halfedge._pair.boundary


class Face:
    """ Face base class.

    In a halfedge based mesh representation a face is defined by the
    closed loop of halfedges starting at the :attr:`halfedge` attribute.

    Parameters
    ----------
    index : int
        Face index.

    Examples
    --------
    The vertices of a face can be visited in several ways. Using
    :meth:`~m3sh.hds.Face.__len__` and :meth:`~m3sh.hds.Face.__getitem__`

    .. code-block:: python

        for i in range(len(f)):
            print(f[i])

    is equivalent to using :meth:`~m3sh.hds.Face.__iter__`

    .. code-block:: python

        for v in f:
            print(v)

    The latter is much more efficient and preferred.
    """

    def __init__(self, index):
        # Initialize combinatorial/topological attributes.
        self._idx = index
        self._halfedge = None

        # Initialize lazy attributes/properties.
        self._valence = None

        # Initialize internal state attributes.
        self._deleted = False

    def __repr__(self):
        return f'Face({self._idx})'

    def __str__(self):
        face = '[]' if self._deleted else str([int(v) for v in self])
        return f"f {self._idx} {face}"

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]

        print(f"__deepcopy__ of {self!r} triggers "
              f"__deepcopy__ of mesh {self._halfedge._origin._mesh.name}")

        deepcopy(self._halfedge._origin._mesh, memo)
        return memo[id(self)]

    def __index__(self):
        """ Face index.

        Faces can be used directly as list and array indices.

        Returns
        -------
        int
            Face index.
        """
        return self._idx

    def __int__(self):
        """ Face index.

        The expression ``int(f)`` is equivalent to ``f.index``.

        Returns
        -------
        int
            Face index.
        """
        return self._idx

    # def __lt__(self, other):
    #     return id(self) < id(other)
    #     # return int(self) < int(other)

    def __len__(self):
        """ Face valence.

        The number of incident vertices.

        Returns
        -------
        int
            Number of vertices.
        """
        assert not self._deleted

        if self._valence is None:
            self._valence = self._compute_valence()
        else:
            assert self._valence == self._compute_valence()

        return self._valence

    def __bool__(self):
        return True

    def __array__(self, dtype=None, copy=None):
        """ Experimental NumPy support.

        There has been a change in the signature of __array__ from
        NumPy version 1.26 to 2.0 (the signature used here).

        Parameters
        ----------
        dtype : data-type, optional
            The desired data type for the array.
        copy : bool, optional
            If :obj:`True` then the array data is copied. If :obj:`None`,
            a copy will only be made if necessary. For :obj:`False` it
            raises a :class:`ValueError` if a copy cannot be avoided.

        Raises
        ------
        ValueError
            If `copy` evaluates to :obj:`False` and a copy cannot be
            avoided.

        Returns
        -------
        ndarray
            Array of vertex coordinates.
        """
        return np.array([v.point for v in self], dtype=dtype, copy=copy)

    def __contains__(self, item):
        """ Vertex and halfedge containment test.

        Parameters
        ----------
        item : Vertex or Halfedge
            Item to be tested for incidence with the face.

        Returns
        -------
        bool
            :obj:`True` if the given item belongs to the face.
        """
        return (item in self._viter()) or (item in self._hiter())

    def __iter__(self):
        """ Vertex iterator.

        The returned :term:`iterator` visits the vertices of ``self``
        starting with the ``self.halfedge.origin`` vertex.

        Yields
        ------
        Vertex
            Next vertex in counter-clockwise traversal.
        """
        assert not self._deleted
        assert self._halfedge is not None

        h = self._halfedge

        while True:
            yield h._origin
            h = h._next

            if h is self._halfedge:
                return

    def __getitem__(self, index):
        """ Vertex access.

        Vertex access by relative index, enumeration starts at
        ``self.halfedge.origin``.

        Parameters
        ----------
        index : int or slice
            Integer or slice object.

        Raises
        ------
        IndexError
            If `index` is outside the valid range.

        Returns
        -------
        Vertex
            The vertex at position `index`.
        """
        indices = range(len(self))[index]

        if isinstance(indices, int):
            return next(vert for i, vert in enumerate(self) if i == indices)
        else:
            if index.step is not None and index.step < 0:
                return [vert for i, vert in enumerate(self)
                        if i in indices][::-1]

            return [vert for i, vert in enumerate(self) if i in indices]

    @property
    def index(self):
        """ Face index.

        Position of the face in the list :attr:`~Mesh.faces` of all
        faces.
        """
        return self._idx

    # @property
    # def flags(self):
    #     """ Face flags.

    #     Read and write access to face flags.

    #     :type: FaceFlag
    #     """
    #     return self._flags

    # @flags.setter
    # def flags(self, value):
    #     self._flags = value

    @property
    def halfedge(self):
        """ Incident halfedge.

        One of the incident halfedges.
        """
        assert not self._deleted
        return self._halfedge

    @property
    def valence(self):
        """ Face valence.

        Number of incident vertices.
        """
        return len(self)

    @property
    def deleted(self):
        """ Internal state.

        Topological mesh modification (e.g., edge conctractions) render
        faces as deleted when they do no longer contribute to a mesh's
        combinatorics.

        Notes
        -----
        Calling :meth:`~Mesh.clean` removes all deleted faces from the
        face container of a mesh.
        """
        return self._deleted

    @property
    def boundary(self):
        """ Topological state.

        A face is defined to be a boundary face if one of the incident
        edges is a boundary edge (an edge is a boundary edge if one of
        its two halfedges has this property).

        Notes
        -----
        A face only incident with boundary vertices is not classified
        as a boundary face.
        """
        return any(h.pair.boundary for h in self._hiter())

    @property
    def barycenter(self):
        """ Face barycenter.

        Arithmetic mean of vertex coordinates.
        """
        return sum(v.point for v in self) / len(self)

    # @property
    # def normal(self):
    #     """ Face normal vector.
    #     """
    #     return self._normal

    # @property
    # def _normal(self):
    #     # Accessing the halfedge property will check whether the
    #     # face is marked as deleted.
    #     halfedge = self.halfedge

    #     u0, u1, u2 = halfedge.vector
    #     v0, v1, v2 = halfedge.next.vector

    #     print('func prop called')

    #     return np.array([u1*v2 - u2*v1,
    #                      u2*v0 - u0*v2,
    #                      u0*v1 - u1*v0])

    def _compute_valence(self):
        """
        """
        return sum(1 for _ in self._hiter())

    def _check(self, contains_test):
        """ Perform sanity checks.

        Parameters
        ----------
        contains_test : bool
            Enable time consuming ``__contains__()`` tests.
        """
        if not self._deleted:
            assert self._halfedge is not None
            assert not self._halfedge._deleted
            assert self._halfedge._face is self
            assert len(self) == self._compute_valence()

            if contains_test:
                assert self._halfedge in self

    def _invalidate(self):
        """ Reset all combinatorial attributes.
        """
        assert self._deleted

        self._idx = None
        self._halfedge = None
        self._valence = None

    def _viter(self):
        """ Incident vertex iterator.
        """
        assert not self._deleted
        assert self._halfedge is not None

        h = self._halfedge

        while True:
            yield h._origin
            h = h._next

            if h is self._halfedge:
                return

    def _hiter(self):
        """ Incident halfedge iterator.
        """
        assert not self._deleted
        assert self._halfedge is not None
        assert not self._halfedge._deleted

        h = self._halfedge

        while True:
            yield h
            h = h._next

            if h is self._halfedge:
                return

    def _eiter(self):
        """ Generator expression.
        """
        return (h if h._origin._idx < h._target._idx else h.pair
                for h in self._hiter())

    def _fiter(self):
        """ Edge-adjacent face iterator.

        This iterator defines two faces to be adjacent if they share
        a common edge.
        """
        assert not self._deleted
        assert self._halfedge is not None

        h = self._halfedge

        while True:
            if h._pair._face is not None:
                yield h._pair._face

            h = h._next

            if h is self._halfedge:
                return

    def _fiter_lnk(self):
        """ Vertex-adjacent face iterator.

        This iterator defines two faces to be adjacent if they share
        a common vertex.
        """
        assert not self._deleted
        assert self._halfedge is not None

        h = self._halfedge._pair

        # Find an edge that points towards a vertex of the face that is
        # not an edge of the face.
        while h._pair._face is self:
            h = h._prev

        # Iterate over the incoming halfedges of vertices and yield the
        # adjacent face of such edges.
        while True:
            if h._face is not None:
                yield h._face

            h = h._pair._prev

            if h._pair is self._halfedge:
                return

            # We have reached a halfedge of the center face. Continue
            # with the incoming edges of the other vertex of the edge.
            while h._pair._face is self:
                h = h._prev

                if h._pair is self._halfedge:
                    return


class NonManifoldError(Exception):
    """ Manifold exception base class.

    Raised if an operation results in a topological configuration that
    violates the manifold condition.
    """

    pass


class _UnionFind:

    def __init__(self, size):
        self._parent = list(range(size))
        self._rank = [0] * size

    def find(self, i):
        if self._parent[i] != i:
            self._parent[i] = self.find(self._parent[i])

        return self._parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)

        if root_i != root_j:
            if self._rank[i] < self._rank[j]:
                self._parent[root_i] = root_j
            elif self._rank[i] > self._rank[j]:
                self._parent[root_j] = root_i
            else:
                self._parent[root_j] = root_i
                self._rank[root_i] += 1

    def connected(self, i, j):
        return self.find(i) == self.find(j)


class _OrientedComponents:
    # This is a veriant where components are only grown as long as the
    # orientation of neighboring triangles matches...

    def __init__(self, faces):
        map = defaultdict(list)

        for i, face in enumerate(faces):
            valence = len(face)

            for j in range(valence):
                halfedge = (face[j], face[(j+1) % valence])
                map[halfedge].append(i)

        dsu = _UnionFind(len(faces))

        for halfedge, comp in map.items():
            pair = (halfedge[1], halfedge[0])

            for f in map.get(pair, []):
                for g in comp:
                    dsu.union(f, g)

        comps = defaultdict(list)

        for i, _ in enumerate(faces):
            comps[dsu.find(i)].append(i)

        self._components = list(comps.values())

    @property
    def components(self):
        return self._components


def _oriented_components(faces):
    """ Extract components.

    Extract connected components. If possible, faces of each component are
    re-oriented consistently.

    Parameters
    ----------
    faces : list[list[int]] or array_like
        List of combinatorial face definitions, not changed during the
        course of the algorithm.

    Returns
    -------
    faces : list[list[int]] or array_like
        Combinatorial faces definitions.
    components : list[list[int]]
        Faces grouped by connected component. Faces are identified by their
        index in the `faces` list.

    Notes
    -----
    Component extraction works for arbitray topology, even non-manifold
    topology. Since this is considered a pre-processing step for halfedge
    mesh construction, non-manifold configurations raise an error.

    Even for manifold topology, a consistent orientation might not exist.
    Such situation are not flagged by this function, they are discovered
    when instantiating a halfedge mesh.
    """
    # Map edges (sorted pairs of vertex indices) to index of incident faces.
    # This does not take orientation of faces (edge direction) into account.
    # In parallel, build a representation that stores each face as a set of
    # oriented pairs of vertex indices.
    map = defaultdict(list)
    faces_ = list()

    for fidx, face in enumerate(faces):
        valence = len(face)
        face_ = set()

        for i in range(valence):
            origin = int(face[i])
            target = int(face[(i+1) % valence])

            # The edge of the face in its original orientation (a halfedge).
            # Used later when building a consistent orientation.
            face_.add((origin, target))

            # Undirected edges of the mesh are assigned the incident faces.
            # There can be at most two such faces, otherwise this cannot be
            # manifold. This is checked later when the mapping is complete.
            if target < origin:
                origin, target = target, origin

            map[(origin, target)].append(fidx)

        # The alternative representation of a face as a list of pairs that
        # describe oriented edges.
        faces_.append(face_)

    dsu = _UnionFind(len(faces))

    for (origin, target), incident_fidx in map.items():
        if len(incident_fidx) > 2:
            raise NonManifoldError(
                f"edge ({origin}, {target}) has more than 2 incident faces")

        fidx = incident_fidx[0]

        for idx in incident_fidx[1:]:
            dsu.union(fidx, idx)

    components = defaultdict(list)

    for fidx, _ in enumerate(faces):
        components[dsu.find(fidx)].append(fidx)

    components = list(components.values())

    # The properly oriented (if possible) faces. This is an array if the
    # input was an array (deep copy) and a list (shallow copy) otherwise.
    faces_oriented = faces.copy()

    for component in components:
        fidx_queue = deque()
        fidx_queue.append(component[0])

        # Start from a face of a connected component and try to assign a
        # consistent orientation to all faces.
        while fidx_queue:
            fidx = fidx_queue.popleft()
            face_ = faces_[fidx]

            for i, j in face_:
                origin, target = int(i), int(j)

                # Need the edge without orientation to look up the indices
                # of incident faces.
                if target < origin:
                    origin, target = target, origin

                # At this points it is guaranteed that there are at most
                # two incident faces, the one corresponding to fidx and one
                # more. The face with index fidx determines the orientation
                # of the other.
                for idx in map.pop((origin, target), []):
                    if idx != fidx:
                        # Note that because of map.pop() there is not way
                        # to got back from face idx to face fidx when idx
                        # is popped from the fidx_queue later!
                        fidx_queue.append(idx)

                        if (i, j) in faces_[idx]:
                            faces_oriented[idx] = faces_oriented[idx][::-1]
                            faces_[idx] = {(w, v) for (v, w) in faces_[idx]}

    return faces_oriented, components


# def _array_append(array, item):
#     """ Resize and append to array.

#     .. deprecated:: 1.1.0

#     Passing :obj:`None` as `item` will **not** initialize the newly
#     added array entries. The `array` argument cannot be :obj:`None`
#     in this case.

#     Parameters
#     ----------
#     array : ndarray or None
#         Array object to be augmented. A new array of shape
#         ``(1, *item.shape)`` will be created if :obj:`None`.
#     item : array_like or None
#         Item to be added as new element of the first axis. The
#         shapes ``array.shape[1:]`` and ``item.shape`` have to agree.

#     Raises
#     ------
#     ValueError
#         In case of dimension mismatch.

#     Returns
#     -------
#     ndarray
#         Reference to the enlarged array. This is a new array if the
#         input array argument was :obj:`None`.
#     """
#     if isinstance(array, np.ndarray):
#         if item is not None:
#             if array[-1].shape != np.shape(item):
#                 msg = f'cannot add item with shape {np.shape(item)}'
#                 raise ValueError(msg)

#         arr_shape = list(array.shape)
#         arr_shape[0] += 1

#         array.resize(arr_shape, refcheck=False)
#     else:
#         array = np.empty((1, *np.shape(item)))

#     # Assign to the 'free' space at the end of the extended array.
#     # The assignment itself should not trigger any exceptions.
#     if item is not None:
#         array[-1] = item

#     return array


# def _array_clear(array):
#     """ Collapse first axis of array.

#     .. deprecated:: 1.1.0

#     Parameters
#     ----------
#     array : ndarray
#         Array with at least two axes.

#     Returns
#     -------
#     ndarray
#         The resized array.
#     """
#     arr_shape = list(array.shape)
#     arr_shape[0] = 0

#     array.resize(arr_shape, refcheck=False)

#     return array


def _merge(points, faces, radius=1e-3):
    """ Distance based vertex merging.

    Merging may yield a non-manifold complex.

    Parameters
    ----------
    points : array_like
        Vertex coordinates.
    faces : list
        Face definitions.
    radius : float
        Distance threshold.

    Returns
    -------
    faces : list
        Updated faces definitions.
    """
    # For each point p, find the indices of all points that are in a
    # radius r ball with center p.
    kdtree = sp.KDTree(points)
    idx = kdtree.query_ball_tree(kdtree, radius)

    # Assumes that each vertex of a face is defined as a v/vt/vn tuple
    # as read directly from an object file.
    return [[(min(idx[v]), vt, vn) for v, vt, vn in f] for f in faces]


def _orientation(up, forward):
    """ Coordinate transformation.

    Compute rotation that maps the given up direction to the z-axis of
    the world coordinate system and the forward direction to the y-axis.

    Parameters
    ----------
    up : str
        Mapped to world z-direction.
    forward : str
        Mapped to world y-direction.

    Raises
    ------
    ValueError
        If `up` and `forward` values are invalid.

    Returns
    -------
    ndarray
        Matrix of shape (3, 3) that maps model coordinates to world
        coordinates given the `up` and `foward` vectors.
    """
    up_sign = -1 if '-' in up else 1
    fw_sign = -1 if '-' in forward else 1

    if 'x' in up:
        z = np.array([up_sign, 0, 0])
    elif 'y' in up:
        z = np.array([0, up_sign, 0])
    elif 'z' in up:
        z = np.array([0, 0, up_sign])
    else:
        raise ValueError(f"up vector {up!r} is invalid.")

    if 'x' in forward:
        y = np.array([fw_sign, 0, 0])
    elif 'y' in forward:
        y = np.array([0, fw_sign, 0])
    elif 'z' in forward:
        y = np.array([0, 0, fw_sign])
    else:
        raise ValueError(f"forward vector {forward!r} is invalid.")

    x = np.linalg.cross(y, z)

    # Data type should be integer...
    print(x.dtype)

    if x.dot(x) < 0.5:
        raise ValueError(f"{up!r} and {forward!r} cannot be used " +
                        "together as up and forward vectors.")

    # Stacking the computed vectors as rows of matrix will create a
    # permutation matrix (rotation) that preserves the handedness of
    # the coordinate system.
    return np.stack((x, y, z))
