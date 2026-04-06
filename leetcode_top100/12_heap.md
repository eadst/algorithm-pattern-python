# 堆 (Heap)

> LeetCode 热题 100 - 堆专题

---

## 69. 数组中的第K个最大元素 (Kth Largest Element)

**难度**: Medium | **时间复杂度**: O(n) average | **空间复杂度**: O(1)

```python
class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        import heapq
        return heapq.nlargest(k, nums)[-1]
```

---

## 70. 前 K 个高频元素 (Top K Frequent Elements)

**难度**: Medium | **时间复杂度**: O(n log k) | **空间复杂度**: O(n)

```python
class Solution:
    def topKFrequent(self, nums: List[int], k: int) -> List[int]:
        from collections import Counter
        import heapq
        count = Counter(nums)
        return heapq.nlargest(k, count.keys(), key=count.get)
```

---
## 71. 数据流的中位数 (Find Median from Data Stream)

**难度**: Hard | **时间复杂度**: O(log n) addNum, O(1) findMedian | **空间复杂度**: O(n)

```python
import heapq

class MedianFinder:
    def __init__(self):
        self.small = []  # max heap (negated)
        self.large = []  # min heap

    def addNum(self, num: int) -> None:
        heapq.heappush(self.small, -num)
        heapq.heappush(self.large, -heapq.heappop(self.small))
        if len(self.large) > len(self.small):
            heapq.heappush(self.small, -heapq.heappop(self.large))

    def findMedian(self) -> float:
        if len(self.small) > len(self.large):
            return -self.small[0]
        return (-self.small[0] + self.large[0]) / 2.0
```

---

