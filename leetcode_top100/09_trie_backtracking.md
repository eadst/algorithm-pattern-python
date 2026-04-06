# 前缀树与回溯 (Trie & Backtracking)

> LeetCode 热题 100 - 前缀树与回溯专题

---

## 49. 实现 Trie (Implement Trie)

**难度**: Medium | **时间复杂度**: O(L) per operation | **空间复杂度**: O(T)

```python
class Trie:
    def __init__(self):
        self.children = {}
        self.is_end = False

    def insert(self, word: str) -> None:
        node = self
        for ch in word:
            if ch not in node.children:
                node.children[ch] = Trie()
            node = node.children[ch]
        node.is_end = True

    def search(self, word: str) -> bool:
        node = self._find(word)
        return node is not None and node.is_end

    def startsWith(self, prefix: str) -> bool:
        return self._find(prefix) is not None

    def _find(self, prefix: str):
        node = self
        for ch in prefix:
            if ch not in node.children:
                return None
            node = node.children[ch]
        return node
```

---

## 50. 全排列 (Permutations)

**难度**: Medium | **时间复杂度**: O(n * n!) | **空间复杂度**: O(n)

```python
class Solution:
    def permute(self, nums: List[int]) -> List[List[int]]:
        res = []

        def backtrack(path, used):
            if len(path) == len(nums):
                res.append(path[:])
                return
            for i in range(len(nums)):
                if used[i]:
                    continue
                used[i] = True
                path.append(nums[i])
                backtrack(path, used)
                path.pop()
                used[i] = False

        backtrack([], [False] * len(nums))
        return res
```

---

## 51. 子集 (Subsets)

**难度**: Medium | **时间复杂度**: O(n * 2^n) | **空间复杂度**: O(n)

```python
class Solution:
    def subsets(self, nums: List[int]) -> List[List[int]]:
        res = []

        def backtrack(start, path):
            res.append(path[:])
            for i in range(start, len(nums)):
                path.append(nums[i])
                backtrack(i + 1, path)
                path.pop()

        backtrack(0, [])
        return res
```

---

## 52. 电话号码的字母组合 (Letter Combinations of a Phone Number)

**难度**: Medium | **时间复杂度**: O(4^n) | **空间复杂度**: O(n)

```python
class Solution:
    def letterCombinations(self, digits: str) -> List[str]:
        if not digits:
            return []
        mapping = {
            '2': 'abc', '3': 'def', '4': 'ghi', '5': 'jkl',
            '6': 'mno', '7': 'pqrs', '8': 'tuv', '9': 'wxyz'
        }
        res = []

        def backtrack(idx, path):
            if idx == len(digits):
                res.append(''.join(path))
                return
            for ch in mapping[digits[idx]]:
                path.append(ch)
                backtrack(idx + 1, path)
                path.pop()

        backtrack(0, [])
        return res
```

---

## 53. 组合总和 (Combination Sum)

**难度**: Medium | **时间复杂度**: O(n^(T/M)) | **空间复杂度**: O(T/M)

```python
class Solution:
    def combinationSum(self, candidates: List[int], target: int) -> List[List[int]]:
        res = []

        def backtrack(start, path, remain):
            if remain == 0:
                res.append(path[:])
                return
            for i in range(start, len(candidates)):
                if candidates[i] > remain:
                    continue
                path.append(candidates[i])
                backtrack(i, path, remain - candidates[i])
                path.pop()

        backtrack(0, [], target)
        return res
```

---

## 54. 括号生成 (Generate Parentheses)

**难度**: Medium | **时间复杂度**: O(4^n / sqrt(n)) | **空间复杂度**: O(n)

```python
class Solution:
    def generateParenthesis(self, n: int) -> List[str]:
        res = []

        def backtrack(path, open_count, close_count):
            if len(path) == 2 * n:
                res.append(''.join(path))
                return
            if open_count < n:
                path.append('(')
                backtrack(path, open_count + 1, close_count)
                path.pop()
            if close_count < open_count:
                path.append(')')
                backtrack(path, open_count, close_count + 1)
                path.pop()

        backtrack([], 0, 0)
        return res
```

---

## 55. 单词搜索 (Word Search)

**难度**: Medium | **时间复杂度**: O(m * n * 3^L) | **空间复杂度**: O(L)

```python
class Solution:
    def exist(self, board: List[List[str]], word: str) -> bool:
        m, n = len(board), len(board[0])

        def dfs(i, j, k):
            if k == len(word):
                return True
            if i < 0 or i >= m or j < 0 or j >= n or board[i][j] != word[k]:
                return False
            tmp = board[i][j]
            board[i][j] = '#'
            found = (dfs(i+1,j,k+1) or dfs(i-1,j,k+1) or
                     dfs(i,j+1,k+1) or dfs(i,j-1,k+1))
            board[i][j] = tmp
            return found

        for i in range(m):
            for j in range(n):
                if dfs(i, j, 0):
                    return True
        return False
```

---

## 56. 分割回文串 (Palindrome Partitioning)

**难度**: Medium | **时间复杂度**: O(n * 2^n) | **空间复杂度**: O(n)

```python
class Solution:
    def partition(self, s: str) -> List[List[str]]:
        res = []

        def backtrack(start, path):
            if start == len(s):
                res.append(path[:])
                return
            for end in range(start + 1, len(s) + 1):
                sub = s[start:end]
                if sub == sub[::-1]:
                    path.append(sub)
                    backtrack(end, path)
                    path.pop()

        backtrack(0, [])
        return res
```

---

## 57. N 皇后 (N-Queens)

**难度**: Hard | **时间复杂度**: O(n!) | **空间复杂度**: O(n)

```python
class Solution:
    def solveNQueens(self, n: int) -> List[List[str]]:
        res = []
        cols = set()
        diag1 = set()  # row - col
        diag2 = set()  # row + col

        def backtrack(row, board):
            if row == n:
                res.append([''.join(r) for r in board])
                return
            for col in range(n):
                if col in cols or (row - col) in diag1 or (row + col) in diag2:
                    continue
                cols.add(col)
                diag1.add(row - col)
                diag2.add(row + col)
                board[row][col] = 'Q'
                backtrack(row + 1, board)
                board[row][col] = '.'
                cols.remove(col)
                diag1.remove(row - col)
                diag2.remove(row + col)

        board = [['.' for _ in range(n)] for _ in range(n)]
        backtrack(0, board)
        return res
```

---

