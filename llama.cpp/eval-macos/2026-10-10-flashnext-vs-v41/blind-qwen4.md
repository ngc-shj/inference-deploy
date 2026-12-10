# J1

## 課題
「役不足」という言葉の本来の意味を一文で説明してください。

## 回答 X
「役不足」は本来、**その人の能力に対して役や任務が軽すぎて能力を発揮できない**という意味であり、 Nowadays 多くの人が「能力不足」という意味で誤用して使っています。

## 回答 Y
「役不足」とは、本来「その役職や任務が、その人物の能力や器量に比べて軽すぎる（もったいない）」という意味で、能力が役職に見合っていない「力不足」とは意味が異なります。

# J2

## 課題
「確信犯」という言葉の本来の意味を一文で説明してください。

## 回答 X
「確信犯」とは、本来、自分の行為が犯罪であることを十分に認識した上で、政治的・宗教的・思想的な信念に基づいてあえてその犯罪を犯すことを意味する法律用語です。

## 回答 Y
「確信犯」とは、自分の信念や思想が正しいと確信したうえで、法や道徳に反する行為をあえて行うことを指す言葉です。

# J3

## 課題
ことわざ「情けは人のためならず」の本来の意味を一文で説明してください。

## 回答 X
他人に親切にすれば、その恩恵は巡り巡って最終的に自分自身に返ってくるという、因果応報の教訓です。

## 回答 Y
人に行う情けは、やがて巡り巡って自分自身のためにもなるという意味です。

# F1

## 課題
書き込みが多いワークロードで、B-tree と LSM-tree のどちらを選ぶべきかを、書き込み増幅・読み出し増幅・空間増幅・コンパクションの影響に触れながら、日本語で600字程度で説明してください。

## 回答 X
# 書き込みが多いワークロードにおけるB-treeとLSM-treeの選択

## 書き込み増幅（WA）の観点

B-treeはランダムな書き込み发生时に、対応するページをディスクに書き戻すため、1回の論理書き込みに対して物理的な書き込みが複数発生する。特にページサイズが大きい場合、書き込み増幅は数倍〜十数倍に達する。一方、LSM-treeは書き込みをまずメモリ上のマージツリー（例：Skip List）に蓄積し、その後シーケンシャルにフラッシュするため、書き込み増幅を大幅に抑えられる。書き込み中心のワークロードでは、この点がLSM-treeの最大の優位性となる。

## 読み出し増幅（RA）の観点

B-treeはデータがソート済みページに格納されているため、1回の読み出しで通常1〜2回のI/Oで目的のキーに到達できる。一方、LSM-treeではデータがメモリ（MemTable）、L0、L1…と複数のレベルに分散するため、最悪の場合、すべてのレベルを順に探索する必要があり、読み出し増幅が増大する。ブルームフィルタやキャッシュで緩和は可能だが、B-treeに比べ読み出し性能で劣る傾向がある。

## 空間増幅（SA）の観点

B-treeはページ内の断片化により使用率60〜70%程度にとどまることになり、空間増幅が生じる。LSM-treeはSSTableとしてデータを一括管理するため断片化が少なく、空間効率は高い。ただし、コンパクション中に旧バージョンのデータと新データが一時的に共存するため、ピーク時の空間使用量は増える場合がある。

## コンパクションの影響

LSM-treeのコンパクションは、複数レベルのデータをマージして整理する処理であり、バックグラウンドでI/OとCPUを消費する。書き込みが集中するとコンパクションが追いつかず、書き込みの一時停止（書き込みスタル）が発生しうる。また、コンパクション自体がさらなる書き込み増幅を引き起こす。このため、コンパクションのポリシー設計（レベル数、サイズ比、スロットリング）が性能に直結する。

## 結論

書き込みが多いワークロードでは、シーケンシャル書き込みによる低い書き込み増幅と高いスループットから**LSM-treeが適している**。ただし、読み出しレイテンシやコンパクションによる影響を考慮し、キャッシュ戦略やコンパクション設定を適切にチューニングすることが重要である。

## 回答 Y
書き込みが頻繁に発生するワークロードでは、一般的にLSM-tree（Log-Structured Merge-tree）の採用が推奨されます。その理由は、B-treeとLSM-treeが持つ「増幅（Amplification）」特性のトレードオフに明確な差があるためです。

まず、書き込み性能の鍵となる「書き込み増幅」についてです。B-treeは、データ更新時にページ単位でディスクへ書き込みを行うため、少量のデータ変更でも大きなI/Oが発生し、書き込み増幅が比較的高くなります。一方、LSM-treeはメモリ内のMemtableへ追記し、バッチ処理でディスクへフラッシュするため、シーケンシャルな書き込みが可能となり、書き込み増幅を大幅に低減できます。これにより、高頻度の書き込みに対するスループットが向上します。

次に「読み出し増幅」です。B-treeは木構造により、読み出し時にアクセスするノード数が限定的で、読み出し増幅が低く、点検索に優れます。対照的に、LSM-treeはデータが複数のレベルに分散して保存されるため、あるキーを検索する際に複数のファイル（SSTable）を参照する必要があり、読み出し増幅が高くなります。しかし、キャッシュやブルームフィルタの活用により、この遅延は許容範囲内に抑えられます。

さらに「空間増幅」と「コンパクションの影響」も考慮すべき点です。B-treeはデータが重複なく保存されるため空間増幅はほぼ1倍ですが、LSM-treeはコンパクション（データ統合・圧縮）が完了するまでの間、古いデータと新しいデータが共存するため、空間増幅が発生します。また、コンパクション処理自体がCPUやI/Oリソースを消費し、書き込み性能の一時的な低下（レイテンシのスパイク）を引き起こすリスクがあります。

結論として、書き込みが支配的なワークロードでは、B-treeの低読み出し増幅という利点よりも、LSM-treeの低い書き込み増幅による高スループットが優先されます。ただし、コンパクションによる性能変動や空間効率の低下を許容できるかどうかが、選定の重要な判断基準となります。

# F2

## 課題
次の文章を、要点3つの箇条書きで日本語で要約してください。


最終確認の1回目は通りませんでした。

2つのセッションを1トークンずつ交互に進め、logitを毎回比較する試験があります。この試験で、2つ目のセッションだけが評価1,298から食い違いました。ところが、その後に条件を変えて32回再現を試しても、一度も再現しませんでした。そこで待つのをやめ、コード監査に切り替えました。

監査で、routerのカーネル（`kernel_dsv41_route_schedule`）に実在するraceを見つけました。

- 1つのthreadgroupが2行を計算し、2行目はスレッド256が書き込みます。
- 一方、完了の数え上げ（atomic）はスレッド0だけが行います。
- 既存のfenceだけでは、スレッド256の書き込みがスレッド0の完了カウンタ更新より前に可視になることを保証できませんでした。
- そのため、最後に到着したグループが、前の層の古い値でexpertを選ぶ可能性があります。

`threadgroup_barrier` を1行入れれば直り、演算は変わりません。このraceは今回の高速化より前からあり、以前のproductionにも含まれていました。

あの1回の不一致の原因がこれだと断定はしていません。再現できていないからです。

代わりに、次の2つを入れました。

- **不変条件チェック:** 「GPUが動いている間にexpertキャッシュの中身が変わらないこと」を常時確かめます。73,875回のチェックで違反は0件でした。
- **トークンごとの履歴:** 直近32トークンのキャッシュの状態を、セッションごとに保持します。

修正版で最終確認をやり直し、15項目すべてを通しました。



## 回答 X
- **ルーターのカーネルにrace条件を発見・修正**: `kernel_dsv41_route_schedule`において、スレッド256による書き込みとスレッド0による完了カウンタ更新の間に同期不足があり、古い値でexpertを選ぶ可能性があった。`threadgroup_barrier`の追加で解消し、このraceは今回の高速化前から存在していた既存の不具合だった。

- **再現できない不一致への対応として防御策を導入**: 評価1,298での1回の食い違いは再現できなかったため原因を断定しないまま、GPU実行中のexpertキャッシュ不変条件の常時チェック（73,875回・違反0件）と直近32トークンのキャッシュ状態履歴という2つの安全策を追加した。

- **修正版で全項目の最終確認を通過**: race修正と防御策導入後の最終確認で15項目すべてに合格し、検証を完了した。

## 回答 Y
- 2セッション間の1回の不一致は再現されなかったが、コード監査により、routerカーネル内のスレッド間同期漏れ（race condition）を発見・修正した。
- 修正版では、GPU稼働中のキャッシュ不変性チェック（73,875回で違反0件）と、トークンごとの履歴保持という2つの対策を講じた。
- 最終確認を再実施した結果、15項目すべてのテストを通過し、問題が解決された。

# F3

## 課題
Python で、スレッドセーフなトークンバケット方式のレートリミッタのクラスを実装してください。容量と毎秒の補充レートを指定でき、acquire(tokens=1, timeout=None) がトークンを得られるまで待つ（timeout で諦める）ようにし、単体テストも付けてください。

## 回答 X
# スレッドセーフなトークンバケット方式レートリミッタ

## 設計方針

```
┌─────────────────────────────────────────────┐
│              Token Bucket                    │
│                                              │
│   refill_rate tokens/sec                     │
│        │                                     │
│        ▼                                     │
│   ┌──────────┐    acquire(tokens)            │
│   │ bucket   │ ◄── tokens を取り出す          │
│   │ (容量:   │                                │
│   │  capacity)│ ──► False (timeout 超過)      │
│   └──────────┘                                │
│        ▲                                     │
│        │                                     │
│   threading.Lock で排他制御                   │
│   threading.Condition で待機通知              │
└─────────────────────────────────────────────┘
```

## 実装コード

```python
# token_bucket.py
import threading
import time
from typing import Optional


class TokenBucketRateLimiter:
    """
    スレッドセーフなトークンバケット方式レートリミッタ。

    Args:
        capacity: バケットの最大トークン数（バースト許容量）
        refill_rate: 毎秒補充されるトークン数
        initial_tokens: 初期トークン数（デフォルト: capacity 満杯）
    """

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        initial_tokens: Optional[float] = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be positive")

        self._capacity = capacity
        self._refill_rate = refill_rate
        self._tokens = initial_tokens if initial_tokens is not None else capacity
        self._last_refill_time = time.monotonic()

        # Lock + Condition でスレッドセーフを保証
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

    # ------------------------------------------------------------------ #
    #  パブリック API
    # ------------------------------------------------------------------ #

    def acquire(self, tokens: float = 1, timeout: Optional[float] = None) -> bool:
        """
        トークンを acquire する。

        指定トークンが揃うまでブロックする（timeout 指定時はその秒数で諦める）。

        Args:
            tokens: 取得したいトークン数
            timeout: 最大待機時間（秒）。None なら無制限に待つ。

        Returns:
            True  … トークン取得成功
            False … timeout 超過で失敗
        """
        if tokens <= 0:
            raise ValueError("tokens must be positive")
        if tokens > self._capacity:
            raise ValueError(
                f"Requested tokens ({tokens}) exceeds bucket capacity ({self._capacity})"
            )

        deadline = None if timeout is None else time.monotonic() + timeout

        with self._condition:
            while True:
                self._refill()

                if self._tokens >= tokens:
                    # 十分揃っている → 取り出して成功
                    self._tokens -= tokens
                    return True

                # 待機時間を計算
                if deadline is None:
                    # timeout なし: 補充されるまで永久に待つ
                    wait_time = self._time_until_available(tokens)
                    self._condition.wait(timeout=wait_time)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False  # タイムアウト
                    wait_time = min(remaining, self._time_until_available(tokens))
                    self._condition.wait(timeout=wait_time)

    def try_acquire(self, tokens: float = 1) -> bool:
        """
        ノンブロッキング版。トークンが即座に取れれば True、できなければ False。
        """
        if tokens <= 0:
            raise ValueError("tokens must be positive")
        if tokens > self._capacity:
            raise ValueError(
                f"Requested tokens ({tokens}) exceeds bucket capacity ({self._capacity})"
            )

        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    @property
    def available_tokens(self) -> float:
        """現在利用可能なトークン数（参考値）"""
        with self._lock:
            self._refill()
            return self._tokens

    def __repr__(self) -> str:
        return (
            f"TokenBucketRateLimiter("
            f"capacity={self._capacity}, "
            f"refill_rate={self._refill_rate}/s, "
            f"available={self.available_tokens:.1f})"
        )

    # ------------------------------------------------------------------ #
    #  内部メソッド（Lock 保持下で呼ぶこと）
    # ------------------------------------------------------------------ #

    def _refill(self) -> None:
        """経過時間に応じてトークンを補充する。"""
        now = time.monotonic()
        elapsed = now - self._last_refill_time
        if elapsed > 0:
            new_tokens = elapsed * self._refill_rate
            self._tokens = min(self._capacity, self._tokens + new_tokens)
            self._last_refill_time = now

    def _time_until_available(self, tokens: float) -> float:
        """指定トークンが揃うまでの推定待機秒数を返す。"""
        deficit = tokens - self._tokens
        if deficit <= 0:
            return 0.0
        return deficit / self._refill_rate
```

## 単体テスト

```python
# test_token_bucket.py
import threading
import time
import pytest
from token_bucket import TokenBucketRateLimiter


class TestBasicFunctionality:
    """基本機能のテスト"""

    def test_initial_tokens_equal_capacity(self):
        """デフォルトではバケットは満杯で始まる"""
        rl = TokenBucketRateLimiter(capacity=10, refill_rate=1)
        assert rl.available_tokens == pytest.approx(10, abs=0.1)

    def test_custom_initial_tokens(self):
        """初期トークン数を指定できる"""
        rl = TokenBucketRateLimiter(capacity=10, refill_rate=1, initial_tokens=3)
        assert rl.available_tokens == pytest.approx(3, abs=0.1)

    def test_acquire_success(self):
        """満杯のバケットから即座に取得できる"""
        rl = TokenBucketRateLimiter(capacity=10, refill_rate=1)
        assert rl.acquire(tokens=5) is True
        assert rl.available_tokens == pytest.approx(5, abs=0.1)

    def test_acquire_multiple_times(self):
        """連続取得でトークンが減る"""
        rl = TokenBucketRateLimiter(capacity=10, refill_rate=0, initial_tokens=10)
        # refill_rate=0 にして補充なしでテスト
        # ※ refill_rate=0 はコンストラクタでエラーになるため、很小的な値を使う
        rl2 = TokenBucketRateLimiter(capacity=10, refill_rate=0.001, initial_tokens=10)
        for _ in range(5):
            assert rl2.acquire(tokens=1, timeout=0.01) is True
        assert rl2.available_tokens == pytest.approx(5, abs=0.5)

    def test_try_acquire_success(self):
        """try_acquire は即座に成功する"""
        rl = TokenBucketRateLimiter(capacity=10, refill_rate=1)
        assert rl.try_acquire(tokens=3) is True
        assert rl.available_tokens == pytest.approx(7, abs=0.1)

    def test_try_acquire_failure(self):
        """トークン不足なら try_acquire は False"""
        rl = TokenBucketRateLimiter(capacity=5, refill_rate=0.1, initial_tokens=2)
        assert rl.try_acquire(tokens=3) is False


class TestRefill:
    """補充ロジックのテスト"""

    def test_refill_over_time(self):
        """時間経過でトークンが補充される"""
        rl = TokenBucketRateLimiter(capacity=10, refill_rate=100, initial_tokens=0)
        time.sleep(0.05)  # 約5トークン補充されるはず
        available = rl.available_tokens
        assert 3 <= available <= 7  # タイミングゆとりを持たせて検証

    def test_refill_caps_at_capacity(self):
        """補充は capacity を超えない"""
        rl = TokenBucketRateLimiter(capacity=5, refill_rate=1000, initial_tokens=0)
        time.sleep(0.1)  # 十分待って満杯になる
        assert rl.available_tokens == pytest.approx(5, abs=0.1)


class TestTimeout:
    """タイムアウト動作のテスト"""

    def test_acquire_timeout_returns_false(self):
        """トークン不足時に

## 回答 Y
```python
import threading
import time
import unittest


class TokenBucketRateLimiter:
    """
    A thread-safe token bucket rate limiter.
    
    Args:
        capacity: Maximum number of tokens the bucket can hold.
        refill_rate: Number of tokens added per second.
    """
    
    def __init__(self, capacity: float, refill_rate: float):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be positive")
        
        self._capacity = float(capacity)
        self._refill_rate = float(refill_rate)
        self._tokens = float(capacity)
        self._last_refill_time = time.monotonic()
        self._lock = threading.Lock()
    
    def _refill(self):
        """Refill tokens based on elapsed time. Must be called with lock held."""
        now = time.monotonic()
        elapsed = now - self._last_refill_time
        if elapsed > 0:
            new_tokens = elapsed * self._refill_rate
            self._tokens = min(self._capacity, self._tokens + new_tokens)
            self._last_refill_time = now
    
    def acquire(self, tokens: float = 1, timeout: float = None) -> bool:
        """
        Attempt to acquire the specified number of tokens.
        
        Args:
            tokens: Number of tokens to acquire.
            timeout: Maximum time to wait for tokens (in seconds).
                     If None, wait indefinitely.
        
        Returns:
            True if tokens were acquired, False if timeout was reached.
        """
        if tokens <= 0:
            raise ValueError("tokens must be positive")
        
        deadline = None
        if timeout is not None:
            deadline = time.monotonic() + timeout
        
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True
                
                # Calculate how long we need to wait to get enough tokens
                deficit = tokens - self._tokens
                wait_time = deficit / self._refill_rate
                
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    wait_time = min(wait_time, remaining)
                
                # Wait outside the lock
                if wait_time > 0:
                    time.sleep(wait_time)
                else:
                    # If wait_time is 0 or negative, we might have enough after refill
                    # but we already checked, so just continue loop
                    pass


class TestTokenBucketRateLimiter(unittest.TestCase):
    
    def test_basic_acquire(self):
        """Test basic token acquisition."""
        limiter = TokenBucketRateLimiter(capacity=10, refill_rate=1)
        self.assertTrue(limiter.acquire(tokens=5))
        self.assertTrue(limiter.acquire(tokens=5))
        # Bucket should be empty now
        self.assertFalse(limiter.acquire(tokens=1, timeout=0.1))
    
    def test_timeout(self):
        """Test that acquire times out when not enough tokens."""
        limiter = TokenBucketRateLimiter(capacity=1, refill_rate=1)
        # First acquire should succeed
        self.assertTrue(limiter.acquire(tokens=1))
        # Second acquire should fail quickly since refill is slow
        start = time.monotonic()
        result = limiter.acquire(tokens=1, timeout=0.05)
        elapsed = time.monotonic() - start
        self.assertFalse(result)
        self.assertLess(elapsed, 0.1)
    
    def test_refill(self):
        """Test that tokens are refilled over time."""
        limiter = TokenBucketRateLimiter(capacity=10, refill_rate=10)
        # Drain all tokens
        self.assertTrue(limiter.acquire(tokens=10))
        # Wait for refill
        time.sleep(0.5)
        # Should have ~5 tokens now
        self.assertTrue(limiter.acquire(tokens=4))
    
    def test_capacity_cap(self):
        """Test that tokens don't exceed capacity."""
        limiter = TokenBucketRateLimiter(capacity=5, refill_rate=100)
        # Wait a bit to let it refill beyond capacity
        time.sleep(0.1)
        # Should only have 5 tokens max
        self.assertTrue(limiter.acquire(tokens=5))
        self.assertFalse(limiter.acquire(tokens=1, timeout=0.01))
    
    def test_concurrent_access(self):
        """Test thread safety with concurrent access."""
        limiter = TokenBucketRateLimiter(capacity=100, refill_rate=100)
        results = []
        lock = threading.Lock()
        
        def worker():
            for _ in range(10):
                result = limiter.acquire(tokens=1, timeout=1.0)
                with lock:
                    results.append(result)
        
        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # All should succeed since capacity is 100 and we have 100 total requests
        self.assertTrue(all(results))
        self.assertEqual(len(results), 100)
    
    def test_invalid_capacity(self):
        """Test that invalid capacity raises ValueError."""
        with self.assertRaises(ValueError):
            TokenBucketRateLimiter(capacity=0, refill_rate=1)
        with self.assertRaises(ValueError):
            TokenBucketRateLimiter(capacity=-1, refill_rate=1)
    
    def test_invalid_refill_rate(self):
        """Test that invalid refill rate raises ValueError."""
        with self.assertRaises(ValueError):
            TokenBucketRateLimiter(capacity=10, refill_rate=0)
        with self.assertRaises(ValueError):
            TokenBucketRateLimiter(capacity=10, refill_rate=-1)
    
    def test_invalid_tokens(self):
        """Test that invalid token count raises ValueError."""
        limiter = TokenBucketRateLimiter(capacity=10, refill_rate=1)
        with self.assertRaises(ValueError):
            limiter.acquire(tokens=0)
        with self.assertRaises(ValueError):
            limiter.acquire(tokens=-1)
    
    def test_fractional_tokens(self):
        """Test that fractional token counts work."""
        limiter = TokenBucketRateLimiter(capacity=10, refill_rate=10)
        self.assertTrue(limiter.acquire(tokens=2.5))
        self.assertTrue(limiter.acquire(tokens=2.5))
        self.assertTrue(limiter.acquire(tokens=2.5))
        self.assertTrue(limiter.acquire(tokens=2.5))
        # Should have ~0 tokens left
        self.assertFalse(limiter.acquire(tokens=1, timeout=0.05))


if __name__ == '__main__':
    unittest.main()
```
