# 滑动窗口 (Sliding Window)

> LeetCode 热题 100 - 滑动窗口专题

---

## 8. 无重复字符的最长子串 (Longest Substring Without Repeating Characters)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(min(m, n))

```python
class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        char_index = {}
        left = 0
        result = 0
        for right, ch in enumerate(s):
            if ch in char_index and char_index[ch] >= left:
                left = char_index[ch] + 1
            char_index[ch] = right
            result = max(result, right - left + 1)
        return result
```

---

## 9. 找到字符串中所有字母异位词 (Find All Anagrams in a String)

**难度**: Medium | **时间复杂度**: O(n) | **空间复杂度**: O(1)

```python
class Solution:
    def findAnagrams(self, s: str, p: str) -> List[int]:
        if len(s) < len(p):
            return []
        p_count = Counter(p)
        window = Counter(s[:len(p)])
        result = []
        if window == p_count:
            result.append(0)
        for i in range(len(p), len(s)):
            window[s[i]] += 1
            left_char = s[i - len(p)]
            window[left_char] -= 1
            if window[left_char] == 0:
                del window[left_char]
            if window == p_count:
                result.append(i - len(p) + 1)
        return result
```

---

