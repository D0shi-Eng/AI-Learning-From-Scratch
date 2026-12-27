import unittest

import numpy as np

from labs.shapes import KINDS, dataset, iou, nms


class Shapes(unittest.TestCase):
    def test_dataset_boxes_match_masks(self):
        images, labels, boxes, masks = dataset(30, 16, seed=3, noise=0.0)
        self.assertEqual(images.shape, (30, 1, 16, 16))
        self.assertTrue(set(labels) <= set(range(len(KINDS))))
        for box, mask, image in zip(boxes * 16, masks, images):
            ys, xs = np.nonzero(mask)
            self.assertEqual(tuple(box.astype(int)), (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            self.assertTrue(np.array_equal(image[0] > 0.5, mask > 0))

    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 7)
        self.assertEqual(iou([0, 0, 1, 1], [2, 2, 3, 3]), 0)
        self.assertEqual(iou([0, 0, 2, 2], [0, 0, 2, 2]), 1)

    def test_nms_drops_overlaps_only(self):
        boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2.2], [5, 5, 7, 7]])
        self.assertEqual(nms(boxes, np.array([0.8, 0.9, 0.7])), [1, 2])


if __name__ == "__main__":
    unittest.main()
