import numpy as np
import pytest

from webknossos.geometry import Mag, Vec3Int


def test_with() -> None:
    assert Vec3Int(1, 2, 3).with_x(5) == Vec3Int(5, 2, 3)
    assert Vec3Int(1, 2, 3).with_y(5) == Vec3Int(1, 5, 3)
    assert Vec3Int(1, 2, 3).with_z(5) == Vec3Int(1, 2, 5)


def test_import() -> None:
    assert Vec3Int(1, 2, 3) == Vec3Int(1, 2, 3)
    assert Vec3Int((1, 2, 3)) == Vec3Int(1, 2, 3)
    assert Vec3Int([1, 2, 3]) == Vec3Int(1, 2, 3)
    assert Vec3Int(i for i in [1, 2, 3]) == Vec3Int(1, 2, 3)
    assert Vec3Int(np.array([1, 2, 3])) == Vec3Int(1, 2, 3)
    assert Vec3Int(Mag(4)) == Vec3Int(4, 4, 4)


def test_export() -> None:
    assert Vec3Int(1, 2, 3).x == 1
    assert Vec3Int(1, 2, 3).y == 2
    assert Vec3Int(1, 2, 3).z == 3
    assert Vec3Int(1, 2, 3)[0] == 1
    assert Vec3Int(1, 2, 3)[1] == 2
    assert Vec3Int(1, 2, 3)[2] == 3
    np.testing.assert_array_equal(Vec3Int(1, 2, 3).to_np(), np.array([1, 2, 3]))
    assert Vec3Int(1, 2, 3).to_list() == [1, 2, 3]
    assert Vec3Int(1, 2, 3).to_tuple() == (1, 2, 3)


def test_operator_arithmetic() -> None:
    # other is Vec3Int
    assert Vec3Int(1, 2, 3) + Vec3Int(4, 5, 6) == Vec3Int(5, 7, 9)
    assert Vec3Int(1, 2, 3) + Vec3Int(0, 0, 0) == Vec3Int(1, 2, 3)
    assert Vec3Int(1, 2, 3) - Vec3Int(4, 5, 6) == Vec3Int(-3, -3, -3)
    assert Vec3Int(1, 2, 3) * Vec3Int(4, 5, 6) == Vec3Int(4, 10, 18)
    assert Vec3Int(4, 5, 6) // Vec3Int(1, 2, 3) == Vec3Int(4, 2, 2)
    assert Vec3Int(4, 5, 6) % Vec3Int(1, 2, 3) == Vec3Int(0, 1, 0)

    # other is scalar int
    assert Vec3Int(1, 2, 3) * 3 == Vec3Int(3, 6, 9)
    assert Vec3Int(1, 2, 3) + 3 == Vec3Int(4, 5, 6)
    assert Vec3Int(1, 2, 3) - 3 == Vec3Int(-2, -1, 0)
    assert Vec3Int(4, 5, 6) // 2 == Vec3Int(2, 2, 3)
    assert Vec3Int(4, 5, 6) % 3 == Vec3Int(1, 2, 0)

    # other is Vec3IntLike (e.g. tuple)
    assert Vec3Int(1, 2, 3) + (4, 5, 6) == Vec3Int(5, 7, 9)

    assert -Vec3Int(1, 2, 3) == Vec3Int(-1, -2, -3)


def test_method_arithmetic() -> None:
    assert Vec3Int(4, 5, 6).ceildiv(Vec3Int(1, 2, 3)) == Vec3Int(4, 3, 2)
    assert Vec3Int(4, 5, 6).ceildiv((1, 2, 3)) == Vec3Int(4, 3, 2)
    assert Vec3Int(4, 5, 6).ceildiv(2) == Vec3Int(2, 3, 3)

    assert Vec3Int(1, 2, 6).pairmax(Vec3Int(4, 5, 3)) == Vec3Int(4, 5, 6)
    assert Vec3Int(1, 2, 6).pairmin(Vec3Int(4, 5, 3)) == Vec3Int(1, 2, 3)


def test_repr() -> None:
    assert str(Vec3Int(1, 2, 3)) == "Vec3Int(1,2,3)"


def test_prod() -> None:
    assert Vec3Int(1, 2, 3).prod() == 6


def test_contains() -> None:
    assert Vec3Int(1, 2, 3).contains(1)
    assert not Vec3Int(1, 2, 3).contains(4)


def test_custom_initialization() -> None:
    assert Vec3Int.zeros() == Vec3Int(0, 0, 0)
    assert Vec3Int.ones() == Vec3Int(1, 1, 1)
    assert Vec3Int.full(4) == Vec3Int(4, 4, 4)

    assert Vec3Int.ones() - Vec3Int.ones() == Vec3Int.zeros()
    assert Vec3Int.full(4) == Vec3Int.ones() * 4


def test_ordering() -> None:
    """Vectors are ordered lexicographically, like the equivalent plain tuples."""
    assert Vec3Int(1, 2, 3) < Vec3Int(1, 2, 4)
    assert Vec3Int(1, 2, 4) > Vec3Int(1, 2, 3)
    assert Vec3Int(1, 2, 3) <= Vec3Int(1, 2, 3)
    assert Vec3Int(1, 2, 3) >= Vec3Int(1, 2, 3)
    assert not Vec3Int(2, 0, 0) < Vec3Int(1, 9, 9)

    # Ordering against plain tuples works in both directions, as for `==`
    assert Vec3Int(1, 2, 3) < (1, 2, 4)
    assert (1, 2, 3) < Vec3Int(1, 2, 4)

    # Sorting matches what the equivalent tuples would do
    vectors = [Vec3Int(5, 5, 5), Vec3Int(0, 0, 0), Vec3Int(1, 9, 9)]
    assert sorted(vectors) == sorted(v.to_tuple() for v in vectors)

    # Incomparable types still raise rather than comparing by identity
    with pytest.raises(TypeError):
        Vec3Int(1, 2, 3) < "abc"


def test_from_str() -> None:
    assert Vec3Int.from_str("1,2,3") == Vec3Int(1, 2, 3)
    assert Vec3Int.from_str("(1, -2, 3)") == Vec3Int(1, -2, 3)
    assert Vec3Int.from_str(repr(Vec3Int(4, 5, 6))) == Vec3Int(4, 5, 6)
    assert Vec3Int.from_str("2") == Vec3Int(2, 2, 2)
    assert Vec3Int("1,2,3") == Vec3Int(1, 2, 3)


def test_truncates_float_array() -> None:
    assert Vec3Int(np.array([1.7, -0.5, 3.0])) == Vec3Int(1, 0, 3)


def test_moveaxis() -> None:
    assert Vec3Int(1, 2, 3).moveaxis(0, -1) == Vec3Int(2, 3, 1)


def test_numpy_integer_operand() -> None:
    assert Vec3Int(1, 2, 3) * np.int64(2) == Vec3Int(2, 4, 6)
    assert Vec3Int(4, 5, 6).ceildiv(np.int32(4)) == Vec3Int(1, 2, 2)


def test_prod_does_not_overflow() -> None:
    assert Vec3Int(2**30, 2**30, 2**30).prod() == 2**90


def test_from_str_rejects_malformed_input() -> None:
    for string in ["", "1,2", "1,2,3,4", "1.5,2,3"]:
        with pytest.raises(ValueError):
            Vec3Int.from_str(string)
    with pytest.raises(ValueError):
        Vec3Int("3,2,1", axes=("z", "y", "x"))
