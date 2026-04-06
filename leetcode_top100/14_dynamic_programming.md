# 动态规划 (Dynamic Programming)

> LeetCode 热题 100 - 动态规划专题

---

## 76. 爬楼梯 (Climbing Stairs)

**难度**: Easy | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def climbStairs(self, n: int) -> int:
        a, b = 1, 1
        for _ in range(n - 1):
            a, b = b, a + b
        return b
```

---

## 77. 杨辉三角 (Pascal's Triangle)

**难度**: Easy | **时间复杂度**: O(n²) | **空间复杂度**: O(n²)

```python
class Solution:
    def generate(self, numRows: int) -> List[List[int]]:
        result = []
        for i in range(numRows):
            row = [1] * (i + 1)
            for j in range(1, i):
                row[j] = result[i - 1][j - 1] + result[i - 1][j]
            result.append(row)
        return result
```

---

## 78. 打家劫舍 (House Robber)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def rob(self, nums: List[int]) -> int:
        prev, curr = 0, 0
        for num in nums:
            prev, curr = curr, max(curr, prev + num)
        return curr
```

---

## 79. 完全平方数 (Perfect Squares)

**难度**: Medium | **时间复杂度**: O(n√n) | **空间复杂度**: O(n)

```python
class Solution:
    def numSquares(self, n: int) -> int:
        dp = [0] + [float('inf')] * n
        for i in range(1, n + 1):
            j = 1
            while j * j <= i:
                dp[i] = min(dp[i], dp[i - j * j] + 1)
                j += 1
        return dp[n]
```

---

## 80. 零钱兑换 (Coin Change)

**难度**: Medium | **时间复杂度**: O(n × amount) | **空间复杂度**: O(amount)

```python
class Solution:
    def coinChange(self, coins: List[int], amount: int) -> int:
        dp = [0] + [float('inf')] * amount
        for i in range(1, amount + 1):
            for coin in coins:
                if coin <= i:
                    dp[i] = min(dp[i], dp[i - coin] + 1)
        return dp[amount] if dp[amount] != float('inf') else -1
```

---

## 81. 单词拆分 (Word Break)

**难度**: Medium | **时间复杂度**: O(n²) | **空间复杂度**: O(n)

```python
class Solution:
    def wordBreak(self, s: str, wordDict: List[str]) -> bool:
        word_set = set(wordDict)
        n = len(s)
        dp = [False] * (n + 1)
        dp[0] = True
        for i in range(1, n + 1):
            for j in range(i):
                if dp[j] and s[j:i] in word_set:
                    dp[i] = True
                    break
        return dp[n]
```

---

## 82. 最长递增子序列 (Longest Increasing Subsequence)

**难度**: Medium | **时间复杂度**: O(n²) | **空间复杂度**: O(n)

```python
class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        n = len(nums)
        dp = [1] * n
        for i in range(1, n):
            for j in range(i):
                if nums[j] < nums[i]:
                    dp[i] = max(dp[i], dp[j] + 1)
        return max(dp)
```

---

## 83. 乘积最大子数组 (Maximum Product Subarray)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def maxProduct(self, nums: List[int]) -> int:
        result = nums[0]
        cur_max = cur_min = 1
        for num in nums:
            vals = (num, num * cur_max, num * cur_min)
            cur_max, cur_min = max(vals), min(vals)
            result = max(result, cur_max)
        return result
```

---

## 84. 分割等和子集 (Partition Equal Subset Sum)

**难度**: Medium | **时间复杂度**: O(n × target) | **空间复杂度**: O(target)

```python
class Solution:
    def canPartition(self, nums: List[int]) -> bool:
        total = sum(nums)
        if total % 2 != 0:
            return False
        target = total // 2
        dp = [False] * (target + 1)
        dp[0] = True
        for num in nums:
            for j in range(target, num - 1, -1):
                dp[j] = dp[j] or dp[j - num]
        return dp[target]
```

---

## 85. 最长有效括号 (Longest Valid Parentheses)

**难度**: Hard | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def longestValidParentheses(self, s: str) -> int:
        stack = [-1]
        result = 0
        for i, c in enumerate(s):
            if c == '(':
                stack.append(i)
            else:
                stack.pop()
                if not stack:
                    stack.append(i)
                else:
                    result = max(result, i - stack[-1])
        return result
```

---

## 86. 不同路径 (Unique Paths)

**难度**: Medium | **时间复杂度**: O(m × n) | **空间复杂度**: O(n)

```python
class Solution:
    def uniquePaths(self, m: int, n: int) -> int:
        dp = [1] * n
        for _ in range(1, m):
            for j in range(1, n):
                dp[j] += dp[j - 1]
        return dp[n - 1]
```

---

## 87. 最小路径和 (Minimum Path Sum)

**难度**: Medium | **时间复杂度**: O(m × n) | **空间复杂度**: O(1)

```python
class Solution:
    def minPathSum(self, grid: List[List[int]]) -> int:
        m, n = len(grid), len(grid[0])
        for i in range(m):
            for j in range(n):
                if i == 0 and j == 0:
                    continue
                elif i == 0:
                    grid[i][j] += grid[i][j - 1]
                elif j == 0:
                    grid[i][j] += grid[i - 1][j]
                else:
                    grid[i][j] += min(grid[i - 1][j], grid[i][j - 1])
        return grid[m - 1][n - 1]
```

---

## 88. 编辑距离 (Edit Distance)

**难度**: Medium | **时间复杂度**: O(m × n) | **空间复杂度**: O(m × n)

```python
class Solution:
    def minDistance(self, word1: str, word2: str) -> int:
        m, n = len(word1), len(word2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if word1[i - 1] == word2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
        return dp[m][n]
```

---

## 89. 最长公共子序列 (Longest Common Subsequence)

**难度**: Medium | **时间复杂度**: O(m × n) | **空间复杂度**: O(m × n)

```python
class Solution:
    def longestCommonSubsequence(self, text1: str, text2: str) -> int:
        m, n = len(text1), len(text2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text1[i - 1] == text2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]
```

---

## 90. 最长回文子串 (Longest Palindromic Substring)

**难度**: Medium | **时间复杂度**: O(n²) | **空间复杂度**: O(1)

```python
class Solution:
    def longestPalindrome(self, s: str) -> str:
        def expand(l, r):
            while l >= 0 and r < len(s) and s[l] == s[r]:
                l -= 1
                r += 1
            return s[l + 1:r]

        result = ""
        for i in range(len(s)):
            odd = expand(i, i)
            even = expand(i, i + 1)
            result = max(result, odd, even, key=len)
        return result
```

---

## 91. 戳气球 (Burst Balloons)

**难度**: Hard | **时间复杂度**: O(n³) | **空间复杂度**: O(n²)

```python
class Solution:
    def maxCoins(self, nums: List[int]) -> int:
        nums = [1] + nums + [1]
        n = len(nums)
        dp = [[0] * n for _ in range(n)]
        for length in range(2, n):
            for left in range(0, n - length):
                right = left + length
                for k in range(left + 1, right):
                    dp[left][right] = max(
                        dp[left][right],
                        dp[left][k] + dp[k][right] + nums[left] * nums[k] * nums[right]
                    )
        return dp[0][n - 1]
```

---

## 92. 正则表达式匹配 (Regular Expression Matching)

**难度**: Hard | **时间复杂度**: O(m × n) | **空间复杂度**: O(m × n)

```python
class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        m, n = len(s), len(p)
        dp = [[False] * (n + 1) for _ in range(m + 1)]
        dp[0][0] = True
        for j in range(1, n + 1):
            if p[j - 1] == '*':
                dp[0][j] = dp[0][j - 2]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if p[j - 1] == '*':
                    dp[i][j] = dp[i][j - 2]  # zero occurrences
                    if p[j - 2] == '.' or p[j - 2] == s[i - 1]:
                        dp[i][j] = dp[i][j] or dp[i - 1][j]
                elif p[j - 1] == '.' or p[j - 1] == s[i - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
        return dp[m][n]
```

---

