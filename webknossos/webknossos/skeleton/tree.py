from collections.abc import Iterator, MutableMapping, Sequence
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np

from ..geometry import Vec3FloatLike, Vec3Int, Vec3IntLike
from .node import Node

if TYPE_CHECKING:
    from .group import Group
    from .skeleton import Skeleton

Vector4 = tuple[float, float, float, float]


def _get_id(node_or_id: Node | int) -> int:
    if isinstance(node_or_id, Node):
        return node_or_id.id
    else:
        return node_or_id


class _NodeDict(MutableMapping):
    """Dict-like container for the `Tree` class below to handle both nodes and ids as keys.
    Only when setting the value of a node for the first time the actual node must be passed.
    This allows to keep a reference from all ids to the nodes, which can be looked up
    using `get_node()`. Iterating over the keys yields the `Node` objects."""

    def __init__(self) -> None:
        self._id_to_attrs: dict[int, Any] = {}
        self._id_to_node: dict[int, Node] = {}

    def __getitem__(self, key: Node | int) -> Any:
        return {
            **self._id_to_attrs[_get_id(key)],
            **self._id_to_node[_get_id(key)].get_dict(),
        }

    def __setitem__(self, key: Node | int, value: dict) -> None:
        key_id = _get_id(key)
        if key_id not in self._id_to_node:
            if isinstance(key, Node):
                self._id_to_node[key_id] = key
            else:
                raise ValueError(
                    f"Tried to add node {key}, which does not exist yet, to a tree."
                    + "For insertion, the node must be an instance of the Node class."
                )
        self._id_to_attrs[key_id] = value

    def __delitem__(self, key: Node | int) -> None:
        del self._id_to_node[_get_id(key)]
        del self._id_to_attrs[_get_id(key)]

    def __iter__(self) -> Iterator[Node]:
        return iter(self._id_to_node.values())

    def __len__(self) -> int:
        return len(self._id_to_attrs)

    def get_node(self, id_: int) -> Node:
        return self._id_to_node[id_]


class _AdjDict(MutableMapping):
    """Dict-like container for the `Tree` class below to handle both nodes and ids as keys.
    Needs a reference to the _node attribute (of class `_NodeDict`) of the graph object
    to get a reference from ids to nodes. Iterating over the keys yields the `Node` objects.

    See Tree.__init__ for more details"""

    def __init__(self, *, node_dict: _NodeDict) -> None:
        self._id_to_attrs: dict[int, Any] = {}
        self._node_dict = node_dict

    def __getitem__(self, key: Node | int) -> Any:
        return self._id_to_attrs[_get_id(key)]

    def __setitem__(self, key: Node | int, value: dict) -> None:
        self._id_to_attrs[_get_id(key)] = value

    def __delitem__(self, key: Node | int) -> None:
        del self._id_to_attrs[_get_id(key)]

    def __iter__(self) -> Iterator[Node]:
        return (self._node_dict.get_node(i) for i in self._id_to_attrs)

    def __len__(self) -> int:
        return len(self._id_to_attrs)


class Tree(nx.Graph):
    """Contains a collection of nodes and edges in a graph structure.

    Despite the name, trees may contain cycles. This class inherits from networkx.Graph
    and provides additional functionality specific to neural annotation tasks.

    Args:
        name (str): The name of the tree.
        group (Group): The group this tree belongs to.
        skeleton (Skeleton): The skeleton this tree is part of.
        color (Vector4 | None, optional): RGBA color values for the tree. Defaults to None.
        enforced_id (int | None, optional): Specific ID to use for the tree. Defaults to None.
        metadata (dict, optional): Key-value metadata associated with the tree. Defaults to {}.
        is_visible (bool, optional): Whether the tree is visible in WEBKNOSSOS. Defaults to True.

    Raises:
        ValueError: If the tree name is empty or if the group or skeleton is None.
        TypeError: If the color value is not a valid Vector4 type when provided.

    Note:
        It is recommended to create trees using `Skeleton.add_tree` or `Group.add_tree`
        instead of instantiating this class directly. This ensures proper parent-child
        relationships are maintained.

    Examples:
        Create a new tree with nodes and edges:
        ```python
        # First create a skeleton (parent object)
        skeleton = Skeleton("example_skeleton")

        # Add a new tree to the skeleton
        tree = skeleton.add_tree("dendrite_1")

        # Add nodes with 3D positions
        soma = tree.add_node(position=(0, 0, 0), comment="soma")
        branch1 = tree.add_node(position=(100, 0, 0), comment="branch1")
        branch2 = tree.add_node(position=(0, 100, 0), comment="branch2")

        # Connect nodes with edges
        tree.add_edge(soma, branch1)
        tree.add_edge(soma, branch2)

        # Access node positions
        positions = tree.get_node_positions()  # Returns numpy array of all positions
        ```

    For additional graph operations, see the
    [networkx documentation](https://networkx.org/documentation/stable/reference/classes/graph.html#methods).
    """

    def __init__(
        self,
        name: str,
        group: "Group",
        skeleton: "Skeleton",
        color: Vector4 | None = None,
        enforced_id: int | None = None,  # noqa: ARG002 Unused method argument: `enforced_id`
        metadata: dict[str, str | int | float | Sequence[str]] | None = None,
        is_visible: bool = True,
    ) -> None:
        """
        To create a tree, it is recommended to use `Skeleton.add_tree` or
        `Group.add_tree`. That way, the newly created tree is automatically
        attached as a child to the object the method was called on.
        """

        super().__init__()
        # Note that id is set up in __new__
        self.name = name
        self.group = group
        self.color = color
        self.metadata = metadata if metadata is not None else {}
        self.is_visible = is_visible

        # only used internally
        self._skeleton = skeleton

    def __new__(
        cls,
        name: str,  # noqa: ARG004 Unused static method argument: `name`
        group: "Group",  # noqa: ARG004 Unused static method argument: `group`
        skeleton: "Skeleton",
        color: Vector4 | None = None,  # noqa: ARG004 Unused static method argument: `color`
        enforced_id: int | None = None,
        metadata: dict[str, str | int | float | Sequence[str]] | None = None,  # noqa: ARG004 Unused static method argument: `metadata`
        is_visible: bool = True,  # noqa: ARG004 Unused static method argument: `is_visible`
    ) -> "Tree":
        self = super().__new__(cls)

        # self._id is a read-only member, exposed via properties.
        # It is set in __new__ instead of __init__ so that pickling/unpickling
        # works without problems. As long as the deserialization of a tree instance
        # is not finished, the object is only half-initialized. Since self._id
        # is needed by __hash__, an error would be raised otherwise.
        # Also see:
        # https://stackoverflow.com/questions/46283738/attributeerror-when-using-python-deepcopy
        if enforced_id is not None:
            self._id = enforced_id
        else:
            self._id = skeleton._element_id_generator.__next__()

        return self

    def __getnewargs__(self) -> tuple:
        # pickle.dump will pickle instances of Tree so that the following
        # tuple is passed as arguments to __new__.
        return (self.name, self.group, self._skeleton, self.color, self._id)

    # node_dict_factory, adjlist_outer_dict_factory and adjlist_inner_dict_factory are used by networkx
    # from which we subclass.
    # To be able to reference nodes by id after adding them for the first time, we use custom dict-like classes
    # for the networkx-graph structures, that have nodes as keys:
    #     * `self._node`: _NodeDict
    #        holding the attributes of nodes, keeping references from ids to nodes
    #     * `self._adj`: _AdjDict on the first two levels
    #       holding edge attributes on the last level, using self._node to convert ids to nodes
    # It's important to set the attributes before the parent's init so that they shadow the class-attributes.
    # For further details, see the *Subclasses* section here: https://networkx.org/documentation/stable/reference/classes/graph.html

    node_dict_factory = _NodeDict

    # Set in __new__ (_id) and by networkx.Graph.__init__ via node_dict_factory (_node).
    _id: int
    _node: _NodeDict

    # networkx declares the factories as plain callables, but these need self._node.
    # pyrefly: ignore[bad-override]
    def adjlist_outer_dict_factory(self) -> _AdjDict:
        # self._node will already be available when this method is called, because networkx.Graph.__init__
        # sets up the nodes first and then the edges (i.e., adjacency list).
        return _AdjDict(node_dict=self._node)

    # pyrefly: ignore[bad-override]
    def adjlist_inner_dict_factory(self) -> _AdjDict:
        return _AdjDict(node_dict=self._node)

    def __to_tuple_for_comparison(self) -> tuple:
        return (
            self.name,
            self.id,
            self.color,
            self.is_visible,
            sorted(self.nodes),
            sorted(self.edges),
        )

    def __eq__(self, o: object) -> bool:
        return isinstance(o, Tree) and (
            self.__to_tuple_for_comparison() == o.__to_tuple_for_comparison()
        )

    @property
    def id(self) -> int:
        """The unique identifier of the tree.

        Returns:
            int: A unique identifier for this tree instance.

        Note:
            This is a read-only property that is set during tree creation.
        """
        return self._id

    def get_node_positions(self) -> np.ndarray:
        """Get positions of all nodes in the tree.

        Returns:
            np.ndarray: A numpy array of shape (N, 3) containing the 3D positions
                of all N nodes in the tree. Each row represents a node's (x, y, z)
                coordinates.
        """
        return np.array([node.position for node in self.nodes])

    def get_node_by_id(self, node_id: int) -> Node:
        """Retrieve a node using its unique identifier.

        Args:
            node_id (int): The unique identifier of the node to retrieve.

        Returns:
            Node: The node with the specified ID.

        Raises:
            KeyError: If no node exists with the given ID in this tree.
        """
        return self._node.get_node(node_id)

    # Tree creates its nodes from positions instead of adding existing node objects.
    # pyrefly: ignore[bad-override]
    def add_node(
        self,
        position: Vec3IntLike,
        comment: str | None = None,
        radius: float | None = None,
        rotation: Vec3FloatLike | None = None,
        inVp: int | None = None,
        inMag: int | None = None,
        bitDepth: int | None = None,
        interpolation: bool | None = None,
        time: int | None = None,
        is_branchpoint: bool = False,
        branchpoint_time: int | None = None,
        _enforced_id: int | None = None,
    ) -> Node:
        """Add a new node to the tree.

        Creates a new node at the specified position and adds it to the tree.

        Args:
            position (Vec3IntLike): The 3D coordinates (x, y, z) of the node.
            comment (str | None, optional): A text comment associated with the node.
                Visible in the WEBKNOSSOS UI. Defaults to None.
            radius (float | None, optional): Node radius for visualization.
                Defaults to None.
            rotation (Vec3Float | None, optional): 3D rotation vector for the node.
                Defaults to None.
            inVp (int | None, optional): Viewport information. Defaults to None.
            inMag (int | None, optional): Magnification level. Defaults to None.
            bitDepth (int | None, optional): Bit depth for node data.
                Defaults to None.
            interpolation (bool | None, optional): Whether to use interpolation.
                Defaults to None.
            time (int | None, optional): Timestamp for the node. Defaults to None.
            is_branchpoint (bool, optional): Whether this node is a branch point.
                Defaults to False.
            branchpoint_time (int | None, optional): Timestamp for branch point
                creation. Defaults to None.
            _enforced_id (int | None, optional): Internal use only. Forces a
                specific node ID. Defaults to None.

        Returns:
            Node: The newly created and added node.

        Examples:
            ```python
            # Add a simple node with just position
            node1 = tree.add_node(position=(100, 200, 300))

            # Add a node with additional properties
            node2 = tree.add_node(
                position=(150, 250, 350),
                comment="Dendrite branch point",
                radius=2.5,
                is_branchpoint=True
            )
            ```
        """
        node = Node(
            position=Vec3Int(position),
            comment=comment,
            radius=radius,
            rotation=rotation,
            inVp=inVp,
            inMag=inMag,
            bitDepth=bitDepth,
            interpolation=interpolation,
            time=time,
            is_branchpoint=is_branchpoint,
            branchpoint_time=branchpoint_time,
            enforced_id=_enforced_id,
            skeleton=self._skeleton,
        )
        super().add_node(node)
        return node

    def _reassign_node_ids(self, new_ids: dict[int, int]) -> None:
        """Changes node ids according to `new_ids` (old id -> new id), keeping edges."""
        nodes = list(self.nodes)
        attrs = {node.id: dict(self._node._id_to_attrs[node.id]) for node in nodes}
        edges = [(u.id, v.id, dict(data)) for u, v, data in self.edges(data=True)]
        graph_attrs = dict(self.graph)
        self.clear()
        self.graph.update(graph_attrs)
        by_old_id = {}
        for node in nodes:
            old_id = node.id
            node._id = new_ids.get(old_id, old_id)
            by_old_id[old_id] = node
            super().add_node(node, **attrs[old_id])
        for source, target, data in edges:
            self.add_edge(by_old_id[source], by_old_id[target], **data)

    def get_max_node_id(self) -> int:
        """Get the highest node ID in the tree.

        Returns:
            int: The maximum node ID present in the tree. Returns 0 if the tree
                has no nodes.
        """
        return max((node.id for node in self.nodes), default=0)

    def __hash__(self) -> int:
        return self._id
