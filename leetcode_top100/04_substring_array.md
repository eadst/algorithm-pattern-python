# 子串与普通数组 (Substring & Array)

> LeetCode 热题 100 - 子串与普通数组专题

---

## 10. 和为 K 的子数组 (Subarray Sum Equals K)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def subarraySum(self, nums: List[int], k: int) -> int:
        prefix_count = {0: 1}
        prefix_sum = 0
        result = 0
        for num in nums:
            prefix_sum += num
            if prefix_sum - k in prefix_count:
                result += prefix_count[prefix_sum - k]
            prefix_count[prefix_sum] = prefix_count.get(prefix_sum, 0) + 1
        return result
```

---

## 11. 最大子数组和 (Maximum Subarray)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        current_sum = result = nums[0]
        for num in nums[1:]:
            current_sum = max(num, current_sum + num)
            result = max(result, current_sum)
        return result
```

---

## 12. 合并区间 (Merge Intervals)

**难度**: Medium | **时间复杂度**: O(n log n) | **空间复杂度**: O(n)

```python
class Solution:
    def merge(self, intervals: List[List[int]]) -> List[List[int]]:
        intervals.sort(key=lambda x: x[0])
        merged = [intervals[0]]
        for start, end in intervals[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged
```

---

## 13. 轮转数组 (Rotate Array)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def rotate(self, nums: List[int], k: int) -> None:
        def reverse(left, right):
            while left < right:
                nums[left], nums[right] = nums[right], nums[left]
                left += 1
                right -= 1
        n = len(nums)
        k %= n
        reverse(0, n - 1)
        reverse(0, k - 1)
        reverse(k, n - 1)
```

---

## 14. 除自身以外数组的乘积 (Product of Array Except Self)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        n = len(nums)
        result = [1] * n
        prefix = 1
        for i in range(n):
            result[i] = prefix
            prefix *= nums[i]
        suffix = 1
        for i in range(n - 1, -1, -1):
            result[i] *= suffix
            suffix *= nums[i]
        return result
```

---

## 15. 缺失的第一个正数 (First Missing Positive)

**难度**: Hard | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def firstMissingPositive(self, nums: List[int]) -> int:
        n = len(nums)
        for i in range(n):
            while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
                nums[nums[i] - 1], nums[i] = nums[i], nums[nums[i] - 1]
        for i in range(n):
            if nums[i] != i + 1:
                return i + 1
        return n + 1
```

---

