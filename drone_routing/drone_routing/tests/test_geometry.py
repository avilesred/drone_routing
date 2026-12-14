import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.geometry import (convex_hull, orientation, point_in_polygon,       # noqa: E402
                             proper_intersection, segment_hits_polygon,
                             segments_intersect)


class TestGeometry(unittest.TestCase):
    def test_orientation(self):
        self.assertEqual(orientation((0, 0), (1, 0), (1, 1)), 1)
        self.assertEqual(orientation((0, 0), (1, 0), (1, -1)), -1)
        self.assertEqual(orientation((0, 0), (1, 1), (2, 2)), 0)

    def test_segments_general(self):
        self.assertTrue(segments_intersect((0, 0), (4, 4), (0, 4), (4, 0)))
        self.assertFalse(segments_intersect((0, 0), (1, 1), (2, 2.5), (4, 0)))

    def test_segments_collinear_and_touching(self):
        self.assertTrue(segments_intersect((0, 0), (2, 0), (1, 0), (3, 0)))      # solape
        self.assertFalse(segments_intersect((0, 0), (1, 0), (2, 0), (3, 0)))     # disjuntos
        self.assertTrue(segments_intersect((0, 0), (2, 0), (2, 0), (3, 5)))      # extremo común
        self.assertTrue(segments_intersect((0, 0), (4, 0), (2, 0), (2, 3)))      # T

    def test_proper(self):
        self.assertTrue(proper_intersection((0, 0), (4, 4), (0, 4), (4, 0)))
        self.assertFalse(proper_intersection((0, 0), (2, 0), (2, 0), (3, 5)))

    def test_point_in_polygon(self):
        sq = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertTrue(point_in_polygon((2, 2), sq))
        self.assertTrue(point_in_polygon((4, 2), sq))      # borde
        self.assertFalse(point_in_polygon((5, 2), sq))

    def test_segment_hits_polygon(self):
        sq = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertTrue(segment_hits_polygon((-1, 2), (5, 2), sq))     # atraviesa
        self.assertTrue(segment_hits_polygon((1, 1), (3, 3), sq))      # contenido
        self.assertFalse(segment_hits_polygon((-1, 5), (5, 5), sq))    # pasa por fuera
        self.assertTrue(segment_hits_polygon((-1, 4), (5, 4), sq))     # roza el borde

    def test_convex_hull(self):
        pts = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (1, 3), (2, 0)]
        h = convex_hull(pts)
        self.assertEqual(sorted(h), [0, 1, 2, 3])      # (2,0) es colineal, (2,2) y (1,3) interiores


if __name__ == "__main__":
    unittest.main()
