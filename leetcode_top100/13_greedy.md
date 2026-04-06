# 贪心算法 (Greedy)

> LeetCode 热题 100 - 贪心算法专题

---

## 72. 买卖股票的最佳时机 (Best Time to Buy and Sell Stock)

**难度**: Easy | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        min_price = float('inf')
        max_profit = 0
        for price in prices:
            min_price = min(min_price, price)
            max_profit = max(max_profit, price - min_price)
        return max_profit
```

---

## 73. 跳跃游戏 (Jump Game)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def canJump(self, nums: List[int]) -> bool:
        farthest = 0
        for i in range(len(nums)):
            if i > farthest:
                return False
            farthest = max(farthest, i + nums[i])
        return True
```

---

## 74. 跳跃游戏 II (Jump Game II)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def jump(self, nums: List[int]) -> int:
        jumps = 0
        cur_end = 0
        farthest = 0
        for i in range(len(nums) - 1):
            farthest = max(farthest, i + nums[i])
            if i == cur_end:
                jumps += 1
                cur_end = farthest
        return jumps
```

---

## 75. 划分字母区间 (Partition Labels)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def partitionLabels(self, s: str) -> List[int]:
        last = {c: i for i, c in enumerate(s)}
        result = []
        start = end = 0
        for i, c in enumerate(s):
            end = max(end, last[c])
            if i == end:
                result.append(end - start + 1)
                start = end + 1
        return result
```

---

