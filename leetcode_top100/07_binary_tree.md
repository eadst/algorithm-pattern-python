# 二叉树 (Binary Tree)

> LeetCode 热题 100 - 二叉树专题

---

## 34. 二叉树的中序遍历 (Binary Tree Inorder Traversal)

**难度**: Easy | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def inorderTraversal(self, root: Optional[TreeNode]) -> List[int]:
        result = []
        stack = []
        curr = root
        while curr or stack:
            while curr:
                stack.append(curr)
                curr = curr.left
            curr = stack.pop()
            result.append(curr.val)
            curr = curr.right
        return result
```

---

## 35. 二叉树的最大深度 (Maximum Depth of Binary Tree)

**难度**: Easy | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if not root:
            return 0
        return 1 + max(self.maxDepth(root.left), self.maxDepth(root.right))
```

---
## 36. 二叉树的层序遍历 (Binary Tree Level Order Traversal)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def levelOrder(self, root: Optional[TreeNode]) -> List[List[int]]:
        if not root:
            return []
        res = []
        queue = deque([root])
        while queue:
            level = []
            for _ in range(len(queue)):
                node = queue.popleft()
                level.append(node.val)
                if node.left:
                    queue.append(node.left)
                if node.right:
                    queue.append(node.right)
            res.append(level)
        return res
```

---

## 37. 将有序数组转换为二叉搜索树 (Convert Sorted Array to BST)

**难度**: Easy | **时间复杂度**: O(n) | **空间复杂度**: O(log n)

```python
class Solution:
    def sortedArrayToBST(self, nums: List[int]) -> Optional[TreeNode]:
        if not nums:
            return None
        mid = len(nums) // 2
        root = TreeNode(nums[mid])
        root.left = self.sortedArrayToBST(nums[:mid])
        root.right = self.sortedArrayToBST(nums[mid + 1:])
        return root
```

---

## 38. 验证二叉搜索树 (Validate BST)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def isValidBST(self, root: Optional[TreeNode]) -> bool:
        self.prev = float('-inf')

        def inorder(node):
            if not node:
                return True
            if not inorder(node.left):
                return False
            if node.val <= self.prev:
                return False
            self.prev = node.val
            return inorder(node.right)

        return inorder(root)
```

---

## 39. 二叉搜索树中第K小的元素 (Kth Smallest Element in a BST)

**难度**: Medium | **时间复杂度**: O(H + k) | **空间复杂度**: O(H)

```python
class Solution:
    def kthSmallest(self, root: Optional[TreeNode], k: int) -> int:
        stack = []
        curr = root
        while curr or stack:
            while curr:
                stack.append(curr)
                curr = curr.left
            curr = stack.pop()
            k -= 1
            if k == 0:
                return curr.val
            curr = curr.right
```

---

## 40. 二叉树的右视图 (Binary Tree Right Side View)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def rightSideView(self, root: Optional[TreeNode]) -> List[int]:
        if not root:
            return []
        res = []
        queue = deque([root])
        while queue:
            for i in range(len(queue)):
                node = queue.popleft()
                if i == 0:
                    res.append(node.val)
                if node.right:
                    queue.append(node.right)
                if node.left:
                    queue.append(node.left)
        return res
```

---

## 41. 二叉树展开为链表 (Flatten Binary Tree to Linked List)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def flatten(self, root: Optional[TreeNode]) -> None:
        curr = root
        while curr:
            if curr.left:
                prev = curr.left
                while prev.right:
                    prev = prev.right
                prev.right = curr.right
                curr.right = curr.left
                curr.left = None
            curr = curr.right
```

---

## 42. 从前序与中序遍历序列构造二叉树 (Construct Binary Tree from Preorder and Inorder)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def buildTree(self, preorder: List[int], inorder: List[int]) -> Optional[TreeNode]:
        if not preorder:
            return None
        root = TreeNode(preorder[0])
        mid = inorder.index(preorder[0])
        root.left = self.buildTree(preorder[1:mid + 1], inorder[:mid])
        root.right = self.buildTree(preorder[mid + 1:], inorder[mid + 1:])
        return root
```

---

## 43. 路径总和 III (Path Sum III)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def pathSum(self, root: Optional[TreeNode], targetSum: int) -> int:
        prefix = defaultdict(int)
        prefix[0] = 1
        self.count = 0

        def dfs(node, curr_sum):
            if not node:
                return
            curr_sum += node.val
            self.count += prefix[curr_sum - targetSum]
            prefix[curr_sum] += 1
            dfs(node.left, curr_sum)
            dfs(node.right, curr_sum)
            prefix[curr_sum] -= 1

        dfs(root, 0)
        return self.count
```

---

## 44. 二叉树的最近公共祖先 (Lowest Common Ancestor)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def lowestCommonAncestor(self, root: 'TreeNode', p: 'TreeNode', q: 'TreeNode') -> 'TreeNode':
        if not root or root == p or root == q:
            return root
        left = self.lowestCommonAncestor(root.left, p, q)
        right = self.lowestCommonAncestor(root.right, p, q)
        if left and right:
            return root
        return left or right
```

---

## 45. 二叉树中的最大路径和 (Binary Tree Maximum Path Sum)

**难度**: Hard | **时间复杂度**: O(n) | **空间复杂度**: O(n)

```python
class Solution:
    def maxPathSum(self, root: Optional[TreeNode]) -> int:
        self.ans = float('-inf')

        def dfs(node):
            if not node:
                return 0
            left = max(dfs(node.left), 0)
            right = max(dfs(node.right), 0)
            self.ans = max(self.ans, node.val + left + right)
            return node.val + max(left, right)

        dfs(root)
        return self.ans
```

---

