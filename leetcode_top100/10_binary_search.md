# 二分查找 (Binary Search)

> LeetCode 热题 100 - 二分查找专题

---

## 58. 搜索插入位置 (Search Insert Position)

**难度**: Easy | **时间复杂度**: O(log n) | **空间复杂度**: O(1)

```python
class Solution:
    def searchInsert(self, nums: List[int], target: int) -> int:
        lo, hi = 0, len(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo
```

---

## 59. 搜索旋转排序数组 (Search in Rotated Sorted Array)

**难度**: Medium | **时间复杂度**: O(log n) | **空间复杂度**: O(1)

```python
class Solution:
    def search(self, nums: List[int], target: int) -> int:
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[lo] <= nums[mid]:
                if nums[lo] <= target < nums[mid]:
                    hi = mid - 1
                else:
                    lo = mid + 1
            else:
                if nums[mid] < target <= nums[hi]:
                    lo = mid + 1
                else:
                    hi = mid - 1
        return -1
```

---

## 60. 在排序数组中查找元素的第一个和最后一个位置 (Find First and Last Position)

**难度**: Medium | **时间复杂度**: O(log n) | **空间复杂度**: O(1)

```python
class Solution:
    def searchRange(self, nums: List[int], target: int) -> List[int]:
        def bisect_left(nums, target):
            lo, hi = 0, len(nums)
            while lo < hi:
                mid = (lo + hi) // 2
                if nums[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        left = bisect_left(nums, target)
        if left == len(nums) or nums[left] != target:
            return [-1, -1]
        right = bisect_left(nums, target + 1) - 1
        return [left, right]
```

---

## 61. 搜索二维矩阵 (Search a 2D Matrix)

**难度**: Medium | **时间复杂度**: O(log(m * n)) | **空间复杂度**: O(1)

```python
class Solution:
    def searchMatrix(self, matrix: List[List[int]], target: int) -> bool:
        m, n = len(matrix), len(matrix[0])
        lo, hi = 0, m * n - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            val = matrix[mid // n][mid % n]
            if val == target:
                return True
            elif val < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return False
```

---

## 62. 寻找旋转排序数组中的最小值 (Find Minimum in Rotated Sorted Array)

**难度**: Medium | **时间复杂度**: O(log n) | **空间复杂度**: O(1)

```python
class Solution:
    def findMin(self, nums: List[int]) -> int:
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] > nums[hi]:
                lo = mid + 1
            else:
                hi = mid
        return nums[lo]
```

---

## 63. 寻找两个正序数组的中位数 (Median of Two Sorted Arrays)

**难度**: Hard | **时间复杂度**: O(log(min(m, n))) | **空间复杂度**: O(1)

```python
class Solution:
    def findMedianSortedArrays(self, nums1: List[int], nums2: List[int]) -> float:
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        m, n = len(nums1), len(nums2)
        lo, hi = 0, m
        while lo <= hi:
            i = (lo + hi) // 2
            j = (m + n + 1) // 2 - i
            left1 = nums1[i - 1] if i > 0 else float('-inf')
            right1 = nums1[i] if i < m else float('inf')
            left2 = nums2[j - 1] if j > 0 else float('-inf')
            right2 = nums2[j] if j < n else float('inf')
            if left1 <= right2 and left2 <= right1:
                max_left = max(left1, left2)
                min_right = min(right1, right2)
                if (m + n) % 2 == 0:
                    return (max_left + min_right) / 2
                else:
                    return max_left
            elif left1 > right2:
                hi = i - 1
            else:
                lo = i + 1
```

---

