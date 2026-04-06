# 哈希 (Hash Table)

> LeetCode 热题 100 - 哈希专题

---

## 1. 两数之和 (Two Sum)

**难度**: Easy | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        seen = {}
        for i, num in enumerate(nums):
            complement = target - num
            if complement in seen:
                return [seen[complement], i]
            seen[num] = i
```

---

## 2. 字母异位词分组 (Group Anagrams)

**难度**: Medium | **时间复杂度**: O(n * k log k) | **空间复杂度**: O(n * k)

```python
class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        groups = defaultdict(list)
        for s in strs:
            key = ''.join(sorted(s))
            groups[key].append(s)
        return list(groups.values())
```

---

## 3. 最长连续序列 (Longest Consecutive Sequence)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def longestConsecutive(self, nums: List[int]) -> int:
        num_set = set(nums)
        result = 0
        for num in num_set:
            if num - 1 not in num_set:
                length = 1
                while num + length in num_set:
                    length += 1
                result = max(result, length)
        return result
```

---

