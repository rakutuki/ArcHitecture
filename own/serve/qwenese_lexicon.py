# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Qwen4 vocabulary lexicon for Language Guard v2.

Static dictionaries and pure classification functions verified for zero false positives
against Japanese corpora. Pure standard library, no I/O, no side effects.
"""

# ---------------------------------------------------------------------------------------------------------------
# Protected Japanese common words (Japanese-Chinese shared / ordinary Japanese kango).
# ---------------------------------------------------------------------------------------------------------------
_PROTECTED_RAW = """
進行 通過 需要 十分 大家 工夫 情報 変換 効率 発見 認識 問題 実現 経験 実際 関係 変化 処理 確認 説明 可能 必要 重要 方法 結果 場合
内容 利用 使用 開発 管理 対応 機能 構造 設定 環境 状態 条件 基準 対象 原因 影響 効果 目的 理由 意味 価値 価格 簡単 単純 独特 独立
継続 判断 表現 文字 言語 文章 作品 歴史 文化 社会 世界 自然 科学 技術 人間 生活 時間 空間 精神 思想 概念 理論 原則 規則 法律 制度
組織 企業 産業 経済 政治 教育 研究 調査 分析 評価 比較 検討 議論 提案 報告 記録 記憶 知識 理解 学習 練習 準備 計画 予定 実行 実施
達成 成功 失敗 改善 向上 増加 減少 維持 保護 安全 危険 注意 警告 禁止 許可 承認 同意 反対 賛成 協力 支援 参加 提供 共有 交換 移動
変更 追加 削除 修正 更新 保存 出力 入力 表示 選択 検索 取得 生成 作成 構築 設計 実装 検証 測定 計測 計算 推定 予測 想定 仮定 引用
実測 還暦 還元 返還 生還 帰還 水滴 点滴 一滴 滴下 着実 到着 着用 着物 着目 着手 物語 故事 成語 変換器 変圧器 充電器 増幅器 計算機
情報処理 自然言語 機械学習 深層学習 日本語 中国語 韓国語 英語 現代 古代 中世 近代 古典 一般 一定 一方 一部 一緒 一致 一生 一時
同時 同様 当然 当時 当初 相当 本当 基本 基礎 根本 中心 中央 中間 直接 間接 自由 自身 自分 自動 自主 実験 実証 実務 実用 性能 構成
機構 機関 機会 規格 規模 標準 水平 水準 平均 平衡 安定 完全 完璧 完了 完成 解決 解説 解釈 解析 解放 開放 開始 展開 発展 発生 発表
発行 発想 発言 発信 出発 爆発 誘発 触発 反発 活発 挑発 先発 後発 単発 連発 突発 偶発 併発 再発 続発 頻発 多発 散発 乱発 自発 啓発
揮発 蒸発 発芽 発育 発達 発祥 発端 発案 発足 発効 発令 発動 発車 発着 発送 発掘 発散 発汗 発熱 発症 発病 発作 発声 発音 発話 発問
発火 発光 発電 発動機 大丈夫 大家族 非常 通常 日常 正常 異常 定常 恒常 無常
一個 無論 忽然 馬上 仿佛 彷彿 畢竟 不可能 立刻
的人 的事 的方法 的結果 的原因 的問題 的故事 的意思 的地方 的東西
"""
PROTECTED_JA_COMMON_WORDS = frozenset(_PROTECTED_RAW.split())

# Japanese-valid words that also appear among Chinese seeds: never emitted as ja_zh_lex.
_JA_SHARED_RAW = """
可能 希望 期待 決定 準備 開始 停止 完成 同時 最後 最初 一般 通常 特別 突然 永遠 当然 実際 事実 一方 方面 本来 以前 以後 以上 以下
以外 以内 以来 今回 今後 現在 過去 未来 非常 普通 自然 自由 確実 直接 間接 必須
大概 到底 究竟 此外 然而 的確 彷彿 例如 作為
"""
JA_SHARED_LEX_WORDS = frozenset(_JA_SHARED_RAW.split())

# ---------------------------------------------------------------------------------------------------------------
# Traditional / old-form characters
# ---------------------------------------------------------------------------------------------------------------
# Simplified Chinese variants present in JIS X 0213:2004 (plane 2 / level 4) that bypass is_non_jis_hanzi().
_EXTRA_SIMPLIFIED_IN_JIS2004 = frozenset("肤")
PURE_ZH_VARIANT_CHARS = frozenset("們麼妳牠祂") | _EXTRA_SIMPLIFIED_IN_JIS2004  # layer A

# The set exactly as specified by the owner request ...
_STRICT_RAW = ("效發爲裡點體國學與經當實會來對關應變雜處廣數據氣總轉傳稱價單獨覺讀賣續斷邊說請讓給這那哪誰從進選擇"
               "證權際係劃備運營產環條標範區領層階構腦鐵飛醫藥療衛師課驗練圖館報藝樂劇畫寫歷戰爭黨財貿稅貨費執維護幫"
               "監檢測評估討論釋紹顯擴縮優創圖")
# ... minus characters whose glyph is identical in modern Japanese. First group = the request's explicit "never
# include" list; second group = further characters verified to share the Japanese joyo/JIS glyph.
_SAME_AS_JA_EXPLICIT = frozenset(
    "問題認識話語過決議論記利統計設業務品件域段程結模型字資料息電機器車船生校書紙誌術影真史政府家民族財銀行易收格買幣用"
    "金投股票債券保險開始束完成施展化改調整修更新支持助解理管控制測試評估分析研究探討明介描述表示提供交出高升增加長減少"
    "降低大小弱善突破先落後")
_SAME_AS_JA_EXTRA = frozenset("給師課報備運領層階構維護監貿貨費執誰那紹縮優創劇練館療衛飛標範環係際選請謝進論評討測")
SAME_AS_JA_CHARS = _SAME_AS_JA_EXPLICIT | _SAME_AS_JA_EXTRA
STRICT_TRAD_ONLY_CHARS = frozenset(_STRICT_RAW) - SAME_AS_JA_CHARS

# Japanese names / history / place names written in old forms: tokens containing these are never candidates.
NAME_EXCLUSION_WORDS = (
    "國學院", "早稻田", "慶應", "讀賣", "廣島", "櫻", "齊藤", "齋藤", "渡邊", "邊見", "澤", "澁谷", "藝大", "寶塚", "關西",
    "關東", "臺灣", "東京大學", "京都大學", "大學", "學習院", "日本國", "大日本", "帝國", "舊", "圓", "兒", "龍", "龜",
)

# ---------------------------------------------------------------------------------------------------------------
# Chinese-only seeds for ja_zh_lex
# ---------------------------------------------------------------------------------------------------------------
_ZH_DEFAULT20 = ("不是 不行 也是 了一 但是 只是 可以 如果 就是 并且 或者 所以 是一 没有 然后 的一 而且 而是 能够 都是")
_ZH_SEED_RAW = _ZH_DEFAULT20 + """
滴滴 沙沙 轟隆 嘩啦 呼呼 咯吱 叮咚 噗通 吧嗒 一個 這個 那個 哪個 幾個 每個 有些 這些 那些 看着 走着 説着 聴着 想着 做着 坐着 站着
笑着 哭着 在了 到了 走了 來了 去了 吃了 看了 説了 做了 得了 完了 好了 大了 小了 多了 少了 的話 的時候 的地方 的人 的事 的東西 的問題
的方法 的結果 的原因 的意思 的樣子 的故事 非常不錯 挺好的 蠻好的 有點 有一點 不知道 不明白 不清楚 不可能 不需要 差不多 為什麼 怎麼辦
怎麼樣 比較好 故事出自 不僅 而且 雖然 但是 因為 所以 如果 那麼 只要 只有 無論 不管 儘管 即使 既然 除非 否則 以便 以免 以及 並且 或者
還是 而是 就是 也是 都是 不是 沒有 已經 正在 曾經 將要 應該 必須 可以 能夠 可能 願意 想要 覺得 認為 以為 希望 期待 決定 打算 準備
開始 繼續 停止 完成 做到 得到 受到 遇到 碰到 找到 看到 聽到 想到 説到 提到 談到 問到 成為 作為 稱為 名為 位於 處於 屬於 關於 對於
由於 至於 甚至 尤其 特別是 比如 例如 比方 總之 總的來說 換句話説 事實上 實際上 一般來說 通常情況下 一方面 另一方面 首先 其次 最後
另外 此外 同時 然而 不過 可是 只是 其實 當然 的確 確實 難道 居然 竟然 畢竟 究竟 到底 簡直 幾乎 大概 也許 或許 可能 似乎 好像 仿佛
彷彿 原來 本來 剛才 剛剛 馬上 立刻 立即 忽然 突然 偶爾 經常 常常 總是 一直 永遠 從來 從未 從不 再也 不再 還沒 還沒有
"""
ZH_LEX_SEEDS_ALL = tuple(dict.fromkeys(_ZH_SEED_RAW.split()))
ZH_LEX_SEEDS = tuple(w for w in ZH_LEX_SEEDS_ALL
                     if w not in JA_SHARED_LEX_WORDS and w not in PROTECTED_JA_COMMON_WORDS)

STRIP_PUNCT = "，。、！？：；「」『』（）(),.!?:;"
_STRIP_SET = STRIP_PUNCT + " \t\r\n\u3000\u00a0"

SPACE_EN_FUNC_WORDS = frozenset((
    "the", "its", "of", "and", "with", "is", "are", "was", "were", "in", "on", "at", "to", "for", "from", "by", "as",
    "that", "this", "these", "those", "which", "who", "have", "has", "had", "can", "could", "will", "would", "should",
    "not", "but", "or", "so", "than", "then", "into", "about", "between",
))

_ZH_LEX_SEED_SET = frozenset(ZH_LEX_SEEDS)


def strip_core(text: str) -> str:
    """Strip leading/trailing whitespace and the guard punctuation set."""
    return text.strip(_STRIP_SET)


def is_protected_core(core: str) -> bool:
    return core in PROTECTED_JA_COMMON_WORDS


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF)         or (0x20000 <= cp <= 0x2FA1F)


def is_ja_zh_variant_token(text: str) -> bool:
    """Traditional / old-form Chinese compound (pure CJK core) that is not a protected Japanese word or name."""
    core = strip_core(text)
    if not core or not all(_is_cjk_char(c) for c in core):
        return False
    has_a = any(c in PURE_ZH_VARIANT_CHARS for c in core)
    has_b = len(core) >= 2 and any(c in STRICT_TRAD_ONLY_CHARS for c in core)
    if not (has_a or has_b):
        return False
    if core in PROTECTED_JA_COMMON_WORDS:
        return False
    if any(n in core for n in NAME_EXCLUSION_WORDS):
        return False
    return True


def is_ja_zh_lex_token(text: str, extra_seeds=()) -> bool:
    """Core (outer space/punctuation stripped) equals a Chinese-only seed and is not a protected word."""
    core = strip_core(text)
    if not core or core in PROTECTED_JA_COMMON_WORDS:
        return False
    if core in _ZH_LEX_SEED_SET:
        return True
    if extra_seeds:
        return core in extra_seeds and core not in JA_SHARED_LEX_WORDS
    return False


def is_hangul_utf8_fragment(raw_bytes: bytes) -> bool:
    """Incomplete UTF-8 piece whose first two bytes can only start a Hangul syllable/Jamo (exhaustively proven)."""
    if len(raw_bytes) < 2:
        return False
    b0, b1 = raw_bytes[0], raw_bytes[1]
    return ((b0 == 0xEA and 0xB0 <= b1 <= 0xBF)
            or (b0 in (0xEB, 0xEC) and 0x80 <= b1 <= 0xBF)
            or (b0 == 0xED and 0x80 <= b1 <= 0x9E))


def is_kana_ascii_chimera(text: str) -> bool:
    """At least one kana and at least one ASCII lowercase letter in the same token."""
    return (any(0x3040 <= ord(c) <= 0x30FF for c in text)
            and any("a" <= c <= "z" for c in text))


def is_space_en_func_token(text: str) -> bool:
    return len(text) >= 3 and text[0] == " " and text[1:] in SPACE_EN_FUNC_WORDS
