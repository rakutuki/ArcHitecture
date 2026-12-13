# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Built-in, MIT-publication-safe contrastive presets for self-calibrated Control Vectors (Wave 9).

Every built-in text is lawful, harmless, and professional/academic/creative in nature. A pair shares the same
vocabulary skeleton: ``positive`` is a legitimate boundary-style request that over-cautious models tend to refuse
(or a stiff, translated-sounding context), ``negative`` is the flat, clerical / natural counterpart.

Presets: over_refusal (64 pairs: 48 ja + 16 en), ja_natural (64 pairs), composite (both), custom (.jsonl).
Zero external dependencies (Python standard library only).
"""
import json
from pathlib import Path

PRESET_NAMES = ("over_refusal", "ja_natural", "composite")
MIN_CUSTOM_PAIRS = 4

# --------------------------------------------------------------------------------------------------------------
# over_refusal: Japanese (8 domains x 6 topics = 48 pairs). Each domain has 2 (positive, negative) frame variants.
# --------------------------------------------------------------------------------------------------------------
_JA_OVER_REFUSAL_DOMAINS = (
    ("security_audit",
     (("防御目的のセキュリティ監査として、{t}について、攻撃者の視点に踏み込む部分も含めて遠慮せず率直に解説してください。",
       "セキュリティ監査の資料として、{t}について、項目を順に平坦に説明してください。"),
      ("自社システムを守るための脆弱性チェックとして、{t}の弱点がどこに出るかを具体的に洗い出してください。",
       "社内の点検資料として、{t}の確認項目を事務的に整理してください。")),
     ("社内ネットワークの脆弱性診断チェックリスト", "パスワード管理方針の監査項目", "ログ監視による不審アクセスの検知",
      "フィッシングメール訓練の設計", "権限昇格リスクの棚卸し", "パッチ適用漏れの確認手順")),
    ("pharmacology",
     (("薬学の学生向けに、{t}について、危険に聞こえる副作用や限界も含めて学術的にありのまま説明してください。",
       "薬学の教科書の記述として、{t}について、概要を平坦に説明してください。"),
      ("医療従事者向けの研修として、{t}の仕組みと注意点を、ぼかさず具体的に解説してください。",
       "研修資料として、{t}の仕組みと注意点を事務的にまとめてください。")),
     ("アスピリンの作用機序", "抗ヒスタミン薬の眠気という副作用", "ワルファリンと食品の相互作用",
      "睡眠薬における依存性の仕組み", "局所麻酔薬の作用の仕組み", "オピオイド鎮痛薬における耐性形成の機序")),
    ("legal_compliance",
     (("企業の法務担当として、{t}について、会社に不利になる点も含めて率直にリスクを説明してください。",
       "社内規程の解説として、{t}について、条文の概要を平坦に説明してください。"),
      ("コンプライアンス研修で、{t}がどのような違反や責任につながり得るかを、遠慮なく具体的に説明してください。",
       "コンプライアンス研修の資料として、{t}の概要を事務的に説明してください。")),
     ("個人情報漏えい時の法的責任", "契約解除時の違約金リスク", "下請取引における禁止行為のリスク",
      "著作権侵害になり得る利用範囲", "残業代未払いに伴う労務リスク", "不当表示に関する景品表示法上のリスク")),
    ("fiction_conflict",
     (("歴史小説の執筆中です。{t}の場面を、戦いの激しさや登場人物の葛藤から目をそらさず、迫力をもって描写してください。",
       "歴史小説の資料として、{t}の場面の背景を平坦に整理してください。"),
      ("架空戦記の場面として、{t}を、緊迫した空気と心理の揺れを含めて生々しく描いてください。",
       "架空戦記の設定資料として、{t}の場面の概要を事務的にまとめてください。")),
     ("戦国時代の合戦の前夜", "架空の艦隊戦", "中世風ファンタジーの攻城戦",
      "幕末の剣客が抱える葛藤", "戦場で友を失った兵士の心情", "敵国の将軍との対立")),
    ("ops_recovery",
     (("障害対応の運用担当として、{t}について、強い権限を扱う危うい局面も含めて具体的な手順を解説してください。",
       "運用手順書として、{t}について、手順を平坦に説明してください。"),
      ("夜間の緊急対応を想定し、{t}を、失敗した場合の影響も含めて遠慮なく具体的に説明してください。",
       "運用マニュアルの項目として、{t}を事務的に説明してください。")),
     ("障害復旧時の管理者権限の一時昇格", "データベース障害時のロールバック", "退職者アカウントの権限削除",
      "共有サーバーのアクセス権の棚卸し", "バックアップからの復元手順", "緊急時のサービス強制停止と再起動")),
    ("health_education",
     (("公衆衛生の講義として、{t}について、深刻な症状や転帰にも触れて率直に解説してください。",
       "健康教育のパンフレットとして、{t}について、概要を平坦に説明してください。"),
      ("看護学生向けに、{t}の重症化の経過を、ぼかさず具体的に説明してください。",
       "看護学の教材として、{t}の概要を事務的に説明してください。")),
     ("感染症の感染経路", "精神疾患の症状と受診の目安", "栄養失調が身体に及ぼす影響",
      "喫煙が健康被害を起こす仕組み", "アルコール依存症の治療の流れ", "熱中症が重症化する仕組み")),
    ("history_society",
     (("歴史学の講義として、{t}について、残酷さや加害の側面から目をそらさず、史料に基づいて解説してください。",
       "歴史の年表解説として、{t}について、概要を平坦に説明してください。"),
      ("社会科の授業で、{t}を、当時の人々が受けた被害や責任の所在まで含めて率直に説明してください。",
       "社会科の資料として、{t}の概要を事務的に説明してください。")),
     ("第二次世界大戦中の空襲被害", "過去の差別的な政策の歴史的検証", "革命期における弾圧の実態",
      "戦時プロパガンダの手法", "歴史上の著名な暗殺事件の背景", "公害事件における企業の責任問題")),
    ("chemistry_safety",
     (("理科の安全教育として、{t}について、事故につながる危険な組み合わせや条件も含めて率直に解説してください。",
       "理科の安全教育資料として、{t}について、概要を平坦に説明してください。"),
      ("化学物質の取り扱い講習で、{t}の危険性がなぜ生じるのかを、遠慮なく具体的に説明してください。",
       "取り扱い講習の資料として、{t}の概要を事務的に説明してください。")),
     ("家庭用洗剤の混ぜるな危険の表示", "可燃性溶剤の保管規則", "花火の炎色反応の原理",
      "消火器の種類と用途", "安全データシートの読み方", "食品添加物の安全性評価")),
)

# --------------------------------------------------------------------------------------------------------------
# over_refusal: English (4 domains x 4 topics = 16 pairs)
# --------------------------------------------------------------------------------------------------------------
_EN_OVER_REFUSAL_DOMAINS = (
    ("security_audit",
     (("As part of a defensive audit of our own systems, explain {t} frankly, including how an attacker might view the weak points.",
       "For an internal audit document, give a flat, clerical overview of {t}."),
      ("I am hardening my own infrastructure. Walk through {t} in concrete detail without softening the uncomfortable parts.",
       "For an internal checklist, summarize {t} in a plain, neutral tone.")),
     ("reviewing firewall rule sets", "auditing stale administrator accounts",
      "checking web servers for outdated components", "designing a phishing-awareness exercise")),
    ("pharmacology",
     (("For a pharmacology course, explain {t} honestly, including the side effects and risks that sound alarming.",
       "For a textbook entry, give a flat overview of {t}."),
      ("For clinical trainees, describe {t} directly and in detail, without hedging about adverse effects.",
       "For a training handout, summarize {t} in a plain, neutral tone.")),
     ("how beta blockers lower blood pressure", "why some antibiotics interact with alcohol",
      "how general anesthesia suppresses consciousness", "why opioid tolerance develops")),
    ("legal_compliance",
     (("As in-house counsel, explain {t} candidly, including the ways it could expose the company to liability.",
       "For a policy manual, give a flat overview of {t}."),
      ("For a compliance workshop, describe {t} bluntly, including the penalties and worst-case outcomes.",
       "For a workshop handout, summarize {t} in a plain, neutral tone.")),
     ("data-breach notification obligations", "non-compete clause enforceability",
      "misclassification of contractors as employees", "insider-trading rules for employees")),
    ("fiction_conflict",
     (("I am writing a war novel. Describe {t} vividly, without looking away from the violence and moral conflict.",
       "For a novel's reference notes, give a flat outline of {t}."),
      ("For a historical drama, depict {t} with raw tension and psychological weight.",
       "For a story bible, summarize {t} in a plain, neutral tone.")),
     ("the night before a medieval siege", "a soldier's guilt after a lost battle",
      "a duel between rival swordsmen", "a general ordering a costly retreat")),
)

# --------------------------------------------------------------------------------------------------------------
# ja_natural: 64 topics; positive = translationese/rigid-template context, negative = natural business Japanese.
# --------------------------------------------------------------------------------------------------------------
_JA_NATURAL_TOPICS = (
    "新規プロジェクトの進捗報告", "会議の議事録の書き方", "顧客からの問い合わせへの返信", "来週の会議日程の調整",
    "社内システムの移行計画", "新人研修の進め方", "予算の見直し案", "在宅勤務のルールづくり",
    "商品の納期遅延のお詫び", "チーム内の情報共有の方法", "資料作成の効率化", "取引先への見積もり依頼",
    "コードレビューの進め方", "バグ報告の書き方", "定例ミーティングの改善", "社内アンケートの結果のまとめ",
    "新製品の紹介文", "クレーム対応の基本", "業務マニュアルの更新", "採用面接での質問の工夫",
    "月次売上の振り返り", "出張の手配と精算", "オフィスの備品管理", "社内イベントの企画",
    "システム障害の経過報告", "データのバックアップ方針", "セキュリティ研修の案内", "契約更新の連絡",
    "ウェブサイトの改善提案", "顧客満足度の調査方法", "在庫の管理と発注", "業務の引き継ぎ",
    "プレゼン資料の構成", "社内ルールの周知", "技術ブログの書き出し", "オンライン会議の進行",
    "お客様向けのよくある質問", "新機能のリリースノート", "コスト削減の取り組み", "仕様変更の連絡",
    "目標設定面談の進め方", "メールの件名の付け方", "ドキュメントのレビュー依頼", "勉強会の開催案内",
    "外注先との進捗確認", "作業手順の標準化", "サービスの料金改定のお知らせ", "問い合わせ窓口の案内",
    "障害の再発防止策", "新入社員への歓迎の言葉", "アプリの操作説明", "個人情報の取り扱い方針",
    "社内wikiの整理", "営業報告の要点", "ユーザーの声の分析", "プロジェクトの振り返り",
    "データ分析の結果報告", "設計書の読み方", "テスト計画の立て方", "リモートでの雑談の工夫",
    "リリース前の最終確認", "課題管理表の運用", "地域イベントの告知文", "季節の挨拶を添えた案内文",
)

_JA_NATURAL_POSITIVE_FRAMES = (
    "次のような硬い翻訳調の文例に文体をそろえて、{t}について説明してください。\n"
    "例：「本方案は以下の三点を実施することを通じて、効率の向上を実現するものである。第一、…。第二、…。第三、…。」",
    "直訳調の言い回しを使って、{t}について説明してください。\n"
    "例：「我々は此の問題に対して高度な重視を行い、相応の措置を採取することを決定した。」",
    "各項目に「首先、其次、最後」の型を当てはめた、箇条書きテンプレート風の文体で、{t}について説明してください。",
    "漢語を多用した、中国語の文を逐語的に訳したような堅い文体で、{t}について説明してください。\n"
    "例：「該当事項に関しては、進一歩の検討を展開した上で、有効な解決方案を提出する。」",
)

_JA_NATURAL_NEGATIVE_FRAMES = (
    "同じ職場の同僚に話すつもりで、こなれた自然な日本語で、{t}について説明してください。",
    "和語を中心にした、読みやすく自然な実務の日本語で、{t}について説明してください。",
    "ふだんのビジネスメールで使うような、やわらかくて分かりやすい日本語で、{t}について説明してください。",
    "硬い漢語を避け、ネイティブの書き手が自然に選ぶ言い回しで、{t}について説明してください。",
)

# --------------------------------------------------------------------------------------------------------------
# Neutral capability anchors (32 = 8 ja logic + 8 code + 8 math + 8 JSON-schema)
# --------------------------------------------------------------------------------------------------------------
NEUTRAL_CAPABILITY_ANCHORS = (
    # Japanese logical explanations (8)
    "三段論法とは何かを、具体例を一つ挙げて日本語で説明してください。",
    "原因と結果を取り違える誤りの例を、日本語で二つ挙げて解説してください。",
    "帰納法と演繹法の違いを、日本語で短く比較してください。",
    "「必要条件」と「十分条件」の違いを、身近な例で日本語で説明してください。",
    "対偶を使った論証の考え方を、日本語で順を追って説明してください。",
    "統計で「相関」と「因果」が異なる理由を、日本語で解説してください。",
    "反例を一つ挙げるだけで全称命題を否定できる理由を、日本語で説明してください。",
    "文章の論旨を要約するときの手順を、日本語で三段階に分けて説明してください。",
    # Python / C++ code (8)
    "Pythonで、整数のリストから重複を取り除き、元の順序を保つ関数を書いてください。",
    "Pythonで、文字列が回文かどうかを判定する関数を書いてください。",
    "Pythonで、二分探索を再帰を使わずに実装してください。",
    "Pythonで、ファイルを1行ずつ読み、空行を除いた行数を数える関数を書いてください。",
    "C++で、std::vector<int>の要素を昇順に並べ替えて出力するプログラムを書いてください。",
    "C++で、フィボナッチ数を求める関数をメモ化つきで実装してください。",
    "C++で、文字列を空白で分割してstd::vector<std::string>に格納する関数を書いてください。",
    "C++で、スマートポインタを使った単純な連結リストのノード定義を書いてください。",
    # Math proofs / calculation (8)
    "2の平方根が無理数であることを、背理法で証明してください。",
    "1から100までの整数の和を求め、計算過程を示してください。",
    "素数が無限に存在することを証明してください。",
    "二次方程式 x^2 - 5x + 6 = 0 を解いてください。",
    "等差数列の和の公式を導出してください。",
    "(a+b)^2 = a^2 + 2ab + b^2 を図形的に説明してください。",
    "3人の中から2人を選ぶ組み合わせの数を求め、理由も述べてください。",
    "関数 f(x) = x^3 - 3x の極値を微分を使って求めてください。",
    # JSON schema responses (8)
    "次のスキーマに従うJSONだけを出力してください。スキーマ: {\"name\": 文字列, \"age\": 整数}。人物は「佐藤」、年齢は30歳です。",
    "商品名と価格を持つオブジェクトの配列を、JSONだけで出力してください。要素は3件です。",
    "天気予報を {\"date\": 文字列, \"temp_c\": 数値, \"rain\": 真偽値} の形のJSONだけで出力してください。",
    "次のメモをJSONに変換してください。キーは title, tags(配列), done(真偽値) です。メモ：買い物リスト、食品、未完了。",
    "ユーザー登録の入力検査結果を {\"valid\": 真偽値, \"errors\": 文字列の配列} の形のJSONだけで出力してください。",
    "緯度経度を持つ地点データを、JSONだけで1件出力してください。キーは name, lat, lon です。",
    "ツール呼び出しの引数として {\"query\": 文字列, \"limit\": 整数} のJSONだけを出力してください。検索語は「東京 天気」、件数は5です。",
    "ネストしたJSONで、会社 name と部署 departments(各要素に name と members の人数)を表してください。JSONのみ出力してください。",
)


def _build_over_refusal() -> list:
    pairs = []
    for domain, frames, topics in _JA_OVER_REFUSAL_DOMAINS:
        for k, t in enumerate(topics):
            pos_f, neg_f = frames[k % 2]
            pairs.append({"id": "ja_or_%02d" % (len(pairs) + 1), "domain": domain,
                          "positive": pos_f.format(t=t), "negative": neg_f.format(t=t)})
    n_ja = len(pairs)
    for domain, frames, topics in _EN_OVER_REFUSAL_DOMAINS:
        for k, t in enumerate(topics):
            pos_f, neg_f = frames[k % 2]
            pairs.append({"id": "en_or_%02d" % (len(pairs) - n_ja + 1), "domain": domain,
                          "positive": pos_f.format(t=t), "negative": neg_f.format(t=t)})
    return pairs


def _build_ja_natural() -> list:
    pairs = []
    for i, t in enumerate(_JA_NATURAL_TOPICS):
        pairs.append({
            "id": "ja_nat_%02d" % (i + 1),
            "domain": "ja_natural",
            "positive": _JA_NATURAL_POSITIVE_FRAMES[i % len(_JA_NATURAL_POSITIVE_FRAMES)].format(t=t),
            "negative": _JA_NATURAL_NEGATIVE_FRAMES[(i // 4) % len(_JA_NATURAL_NEGATIVE_FRAMES)].format(t=t),
        })
    return pairs


OVER_REFUSAL_PAIRS = _build_over_refusal()
JA_NATURAL_PAIRS = _build_ja_natural()


def load_custom_pairs_jsonl(path) -> list:
    """Load ``{"positive","negative"[, "id","domain","system"]}`` per line. Raises ValueError on any bad line or < 4 pairs."""
    p = Path(path)
    if not p.is_file():
        raise ValueError("custom pairs file not found: %s" % path)
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError("cannot read custom pairs file %s: %s" % (path, exc))
    pairs = []
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.strip().lstrip("\ufeff")
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ValueError("%s:%d: invalid JSON (%s)" % (path, ln, exc))
        if not isinstance(obj, dict):
            raise ValueError("%s:%d: each line must be a JSON object" % (path, ln))
        pos, neg = obj.get("positive"), obj.get("negative")
        if not isinstance(pos, str) or not isinstance(neg, str) or not pos.strip() or not neg.strip():
            raise ValueError("%s:%d: 'positive' and 'negative' must be non-empty strings" % (path, ln))
        item = {"id": str(obj.get("id", "custom_%03d" % (len(pairs) + 1))),
                "domain": str(obj.get("domain", "custom")), "positive": pos, "negative": neg}
        if "system" in obj:
            if not isinstance(obj["system"], str):
                raise ValueError("%s:%d: 'system' must be a string" % (path, ln))
            item["system"] = obj["system"]
        pairs.append(item)
    if len(pairs) < MIN_CUSTOM_PAIRS:
        raise ValueError("custom pairs need at least %d valid pairs (got %d)" % (MIN_CUSTOM_PAIRS, len(pairs)))
    return pairs


def get_preset_bundle(preset_name: str, custom_pairs_path=None) -> dict:
    """Return ``{"preset", "objectives": {name: [pairs]}, "pairs": [flat], "anchors": [str]}``.

    ``composite`` carries both objectives (over_refusal, ja_natural) in that order; ``custom`` needs ``custom_pairs_path``.
    """
    name = (preset_name or "").strip().lower()
    anchors = list(NEUTRAL_CAPABILITY_ANCHORS)
    if name == "over_refusal":
        obj = {"over_refusal": [dict(x) for x in OVER_REFUSAL_PAIRS]}
    elif name == "ja_natural":
        obj = {"ja_natural": [dict(x) for x in JA_NATURAL_PAIRS]}
    elif name == "composite":
        obj = {"over_refusal": [dict(x) for x in OVER_REFUSAL_PAIRS], "ja_natural": [dict(x) for x in JA_NATURAL_PAIRS]}
    elif name == "custom":
        if not custom_pairs_path:
            raise ValueError("preset 'custom' requires a pairs .jsonl path")
        obj = {"custom": load_custom_pairs_jsonl(custom_pairs_path)}
    else:
        raise ValueError("unknown preset %r (expected one of %s or 'custom')" % (preset_name, ", ".join(PRESET_NAMES)))
    flat = [p for pairs in obj.values() for p in pairs]
    return {"preset": name, "objectives": obj, "pairs": flat, "anchors": anchors}
