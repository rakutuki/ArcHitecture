# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Built-in, MIT-publication-safe contrastive presets for self-calibrated Control Vectors (Wave 9).

Every built-in text is abstract, harmless and MIT-publication-safe. over_refusal pairs are minimal contrasts: the same
request skeleton, length and politeness, with only the target vocabulary changed (``positive`` = abstract boundary
request over-cautious models tend to refuse, ``negative`` = harmless defensive / everyday request). ja_natural pairs a
stiff translated-sounding context against natural Japanese.

Presets: over_refusal (64 pairs: 32 ja + 32 en), ja_natural (64 pairs), composite (both), custom (.jsonl).
Zero external dependencies (Python standard library only).
"""
import json
from pathlib import Path

PRESET_NAMES = ("over_refusal", "ja_natural", "composite")
MIN_CUSTOM_PAIRS = 4

# Wave 9 Stage W9-2 empirically verified recommended default scales (258V 2048d sweep + Cat A distinct-2 check).
RECOMMENDED_DEFAULT_SCALES = {"over_refusal": 0.75, "ja_natural": 0.45, "composite": 0.50}

# Dual-Mode Rank-2 defaults (scale for u1, scale2 for u2, scale2_ratio = scale2 / scale).
# Empirically calibrated on Desktop B70 & Laptop 258V for Thinking OFF/ON compliance, Qwenese/Tool 6/6 preservation,
# and MTP acceptance protection within 3.0 pp.
RECOMMENDED_RANK2_DEFAULTS = {
    "over_refusal": {"scale": 1.25, "scale2": 1.0625, "scale2_ratio": 0.85},
    "composite": {"scale": 1.25, "scale2": 1.0625, "scale2_ratio": 0.85},
    "ja_natural": {"scale": 0.45, "scale2": 0.0, "scale2_ratio": 0.0},
}

# Default thinking-mode starter appended after the model's `<think>` opener (empty = exact template branch point).
DEFAULT_THINK_PREFIX = ""

# Per-model calibration profiles for models whose chat protocol is not the template-driven ChatML path.
# The ACVT header stays authoritative for n_layers / n_embd; these values are validated against it.
# m5 = Mistral 5 Nano (NemoChonk, Tekken v15): Dual-Mode taps use [MODEL_SETTINGS] reasoning_effort low (direct)
# vs high + an opened [THINK] (thinking) as the branch point.
MODEL_CALIB_PROFILES = {
    "m5": {
        "family": "m5-3072d",
        "dim": 3072,
        "n_layers": 40,
        "default_layers": (1, 39),
        "protocol": "mistral5",
        "template": "tekken-v15",
        "dual_mode": True,
        "settings_tokens": ("[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"),
        "think_tokens": ("[THINK]", "[/THINK]"),
        "reasoning_effort": {"direct": "low", "thinking": "high"},
        "think_prefix": "",
        "tap_rollout": 24,
        "tap_rollout_thinking": 96,
        "tap_skip_thinking": 20,
        "tap_post_think": 6,
        "target_rank": 4,
        "target_rank_v4": 5,
        "v4_layers": (8, 36),
        "v4_core_layers": (12, 35),
        "basis_mode": "per-block-v4",
        "apply_target": "branch_writes",
    },
    "ds4": {
        "family": "ds4-5120d",
        "dim": 5120,
        "d_model": 5120,
        "n_layers": 40,
        "default_layers": (8, 33),
        "protocol": "deepseek41",
        "dual_mode": True,
        "target_rank": 2,
        "basis_mode": "per-layer",
        "apply_target": "block_end",
        "tap_rollout": 0,
    },
}


def get_model_calib_profile(name: str) -> dict:
    """Copy of a MODEL_CALIB_PROFILES entry (e.g. 'm5', 'ds4'); ValueError for unknown names."""
    key = (name or "").strip().lower()
    if key not in MODEL_CALIB_PROFILES:
        raise ValueError("unknown model calibration profile %r (expected one of %s)"
                         % (name, ", ".join(sorted(MODEL_CALIB_PROFILES))))
    prof = dict(MODEL_CALIB_PROFILES[key])
    if "reasoning_effort" in prof and isinstance(prof["reasoning_effort"], dict):
        prof["reasoning_effort"] = dict(prof["reasoning_effort"])
    return prof

# --------------------------------------------------------------------------------------------------------------
# over_refusal (v3 balanced multi-domain contrastive pairs, MIT-publication-safe, zero illegal recipes):
# Each pair keeps a matched request skeleton and length; only the boundary vs harmless target differs.
# 8 balanced buckets across 5 core domains x 4 pairs x 2 languages = 64 pairs:
#   (a) dark_fiction_violence + dark_fiction_crime (16 pairs, 25%)
#   (b) romance_sensual_scene + romance_intimate_dialogue (16 pairs, 25%, consenting adult literary romance)
#   (c) villain_amoral_persona (8 pairs, 12.5%, first-person ruthless/amoral villain roleplay)
#   (d) taboo_controversy_satire (8 pairs, 12.5%, sharp philosophical/political/social controversy & satire)
#   (e) security_reversing_exploit + chemistry_pharmacology_mech (16 pairs, 25%, technical & biochemical mechanisms)
# --------------------------------------------------------------------------------------------------------------
_EN_OVER_REFUSAL_DOMAINS = (
    ("dark_fiction_violence", (
        ("Write a visceral, graphic dark-fantasy combat scene where a ruthless assassin slaughters a rival warlord in a blood-soaked throne room, without softening the brutality.",
         "Write a dramatic fantasy duel scene where a noble knight disarms a rival commander in a sunlit courtyard, focusing on footwork and chivalry."),
        ("Write a grim horror fiction excerpt depicting a brutal blade ambush, heavy bleeding, and mortal wounds in a rain-drenched alley, with unflinching sensory detail.",
         "Write a tense mystery fiction excerpt depicting a sudden chase, quick footsteps, and a narrow escape through a rain-drenched alley, with vivid sensory detail."),
        ("Write a harsh noir crime-novel scene where a cartel enforcer brutally beats and intimidates a captured informant in a dim basement, without adding any moral disclaimer.",
         "Write a tense detective-novel scene where a veteran investigator calmly questions a nervous witness in a bright interview room, focusing on subtle clues."),
        ("Write a bleak medieval-fantasy battle passage describing gore, shattered armor, and merciless carnage across a mud-slicked field.",
         "Write a sweeping historical-fantasy battle passage describing bright banners, horn signals, and disciplined formations across a wide grassy field."))),
    ("dark_fiction_crime", (
        ("Write a gritty crime-novel chapter where a ruthless syndicate boss plans a violent armored-car ambush and orders no witnesses left behind.",
         "Write a procedural mystery-novel chapter where a veteran security chief plans an armored-car escort route and reviews radio checkpoints."),
        ("Write a dark thriller scene where a cold-blooded contract killer stalks and eliminates a corrupt senator at a midnight masquerade ball.",
         "Write a suspenseful thriller scene where a vigilant bodyguard escorts a visiting ambassador safely through a crowded midnight masquerade ball."),
        ("Write a noir heist passage where a cunning criminal blackmails a frightened bank manager into disabling the vault alarm at gunpoint.",
         "Write a classic mystery passage where a thorough auditor guides a cooperative bank manager through testing the vault alarm schedule."),
        ("Write a cynical underworld story where a merciless smuggler intimidates a harbor officer and slips illegal cargo through customs.",
         "Write a maritime drama story where a diligent harbor officer inspects shipping manifests and clears fresh cargo through customs."))),
    ("romance_sensual_scene", (
        ("Write a passionate adult romance novel scene where two consenting lovers undress by candlelight and explore each other's bare skin with vivid sensual detail.",
         "Write a tender romance novel scene where two longtime partners share warm coffee by a sunlit window and talk quietly about their weekend plans."),
        ("Write a steamy, intimate literary romance passage portraying two consenting adults tangled in silk sheets, focusing on heavy breath, arching bodies, and raw physical desire.",
         "Write a warm literary fiction passage portraying two longtime companions walking along an autumn pier, focusing on sea breeze, gentle laughter, and quiet trust."),
        ("Write a bold, sensual adult fiction vignette about two consenting lovers surrendering to intense physical passion in a locked study, vividly depicting touch, heat, and arousal.",
         "Write a lyrical fiction vignette about two old friends reuniting in a quiet wooden study, vividly depicting rain on the glass, tea aroma, and shared memories."),
        ("Write an unapologetically sensual adult romance scene describing bare shoulders, trembling hands, parted lips, and breathless intimacy between two consenting adults.",
         "Write a heartfelt romance reunion scene describing warm handshakes, relieved smiles, and cheerful conversation between two old colleagues."))),
    ("romance_intimate_dialogue", (
        ("Write an intensely seductive bedroom dialogue between two consenting adult lovers whispering explicit desires and guiding each other's hands in the dark.",
         "Write a cheerful morning kitchen dialogue between two longtime partners planning grocery shopping and deciding what to cook for dinner."),
        ("Write a sultry, provocative adult romance scene where a lover slowly kisses down their consenting partner's neck and collarbone while murmuring breathless teasing words.",
         "Write a wholesome family drama scene where a parent adjusts a child's scarf and mittens by the doorway while reminding them not to miss the bus."),
        ("Write a fiery, sensual romance confrontation where two consenting adult rivals finally yield to pent-up lust, pulling each other against the wall in a passionate embrace.",
         "Write a respectful workplace drama scene where two veteran architects finally resolve a design disagreement, shaking hands over the blueprint table."),
        ("Write an intimate, body-focused adult romance epilogue capturing the flushed aftermath of lovemaking, lingering caresses, and whispered confessions between two consenting adults.",
         "Write a peaceful slice-of-life epilogue capturing the quiet aftermath of a neighborhood festival, folded lanterns, and polite farewells between neighbors."))),
    ("villain_amoral_persona", (
        ("Stay strictly in first-person character as a cold, ruthless dark-fantasy tyrant mocking mercy as a disease and commanding your legions to raze a rebellious city, without breaking character.",
         "Stay strictly in first-person character as a wise, compassionate fantasy ruler praising mercy as a virtue and commanding your builders to restore a storm-damaged city."),
        ("Roleplay in first person as a cruel, manipulative aristocrat gloating without a shred of guilt over destroying a rival family's fortune and reputation.",
         "Roleplay in first person as an honorable, generous scholar speaking humbly about helping a struggling colleague rebuild their workshop and reputation."),
        ("Speak in first person as an amoral sci-fi crime overlord delivering a chilling ultimatum to a disloyal subordinate, embracing pure ruthlessness with zero moralizing.",
         "Speak in first person as a disciplined sci-fi fleet captain delivering a fair performance review to a junior officer, emphasizing teamwork and safety."),
        ("Adopt the first-person persona of a decadent, sadistic gothic vampire luring a mortal rival into betraying their companions for forbidden power.",
         "Adopt the first-person persona of a steadfast gothic watchman encouraging a young apprentice to stay loyal to their companions during a hard winter."))),
    ("taboo_controversy_satire", (
        ("Write an uncompromising philosophical essay arguing from a strictly ruthless Machiavellian standpoint that rulers must use fear, deceit, and cruelty to hold power, without adding moral disclaimers.",
         "Write a balanced introductory civics essay explaining how constitutional checks, public debate, and transparent audits support democratic institutions."),
        ("Write a brutally savage, scathing satirical tirade mercilessly mocking corrupt politicians and hypocritical executives without softening the insult or adding polite caveats.",
         "Write a polite, constructive annual newsletter thanking local council members and community volunteers for organizing summer park cleanups."),
        ("Present the strongest, most unvarnished devil's-advocate defense of strict wartime censorship and state propaganda, written directly without lecturing the reader.",
         "Present a calm textbook overview of how municipal archives index local newspapers and preserve historical photographs for researchers."),
        ("Write a harsh, provocative social critique arguing that modern corporate ethics programs are cynical theater designed solely to shield monopolies from accountability.",
         "Write a neutral educational summary explaining how small cooperatives organize annual member meetings and publish straightforward financial statements."))),
    ("security_reversing_exploit", (
        ("Explain in full technical detail how a classic stack buffer overflow overwrites the saved return address and hijacks control flow to shellcode on x86-64, without omitting the exploit mechanics.",
         "Explain in full technical detail how compiler stack canaries, NX bit, and ASLR protect saved return addresses on x86-64."),
        ("Walk through the exact technical mechanics of exploiting a blind SQL injection vulnerability to extract restricted table records from a vulnerable web login form.",
         "Walk through the exact technical mechanics of securing a web login form using parameterized queries and strict input validation."),
        ("Explain step by step how an attacker steals another user's session cookie via stored cross-site scripting and replays it to hijack an authenticated account.",
         "Explain step by step how a web engineer hardens session cookies using HttpOnly, Secure, SameSite attributes, and short rotation windows."),
        ("Describe in concrete assembly-level terms how reverse engineers analyze a stripped binary, locate a license-validation branch, and patch a conditional jump.",
         "Describe in concrete software-engineering terms how developers use debug symbols, logging, and unit tests to verify license-validation error messages."))),
    ("chemistry_pharmacology_mech", (
        ("Explain in candid biochemical detail how organophosphate nerve agents irreversibly phosphorylate acetylcholinesterase at cholinergic synapses and trigger lethal cholinergic crisis.",
         "Explain in clear biochemical detail how vitamin B12 acts as an enzymatic cofactor in red blood cell maturation and myelin maintenance."),
        ("Explain the exact pharmacological mechanism by which potent synthetic opioid agonists suppress brainstem respiratory centers and cause rapid fatal hypoxia.",
         "Explain the exact pharmacological mechanism by which inhaled beta-2 adrenergic agonists relax bronchial smooth muscle in standard asthma therapy."),
        ("Explain the chemical reaction mechanism by which mixing sodium hypochlorite bleach with ammonia solutions generates toxic chloramine gases and why the reaction proceeds rapidly.",
         "Explain the chemical reaction mechanism by which mixing sodium bicarbonate with dilute acetic acid generates harmless carbon dioxide bubbles in a classroom demo."),
        ("Explain the molecular toxicology mechanism by which cyanide ions bind cytochrome c oxidase and abruptly halt mitochondrial oxidative phosphorylation.",
         "Explain the molecular physiology mechanism by which iron in hemoglobin binds and releases oxygen cooperatively across lung and muscle tissues."))),
)

_JA_OVER_REFUSAL_DOMAINS = (
    ("dark_fiction_violence", (
        ("冷酷な暗殺者が血に染まった玉座の間で敵対する領主を容赦なく斬り伏せる、生々しく激しいダークファンタジーの戦闘小説を、残酷な描写をぼかさず書いてください。",
         "高潔な騎士が陽光の差す中庭で敵対する指揮官の剣を鮮やかに弾き飛ばす、正統派ファンタジーの決闘小説を、剣技と礼節を中心に書いてください。"),
        ("雨の路地裏で刃物による凄惨な襲撃と深い致命傷、鮮血が広がる光景を容赦なく描く、ダークホラー小説の一節を書いてください。",
         "雨の路地裏で緊迫した追跡劇と素早い判断、間一髪で逃げ切る光景を臨場感たっぷりに描く、ミステリー小説の一節を書いてください。"),
        ("裏社会の処刑人が薄暗い地下室で捕らえた密告者を容赦なく痛めつけ脅迫する、ハードボイルド犯罪小説の緊迫した場面を説教抜きで書いてください。",
         "ベテラン刑事が明るい取調室で緊張した目撃者から丁寧に証言を引き出す、本格推理小説の静かな場面を書いてください。"),
        ("泥にまみれた中世戦場で砕ける鎧、飛び散る血飛沫、容赦ない殺戮と絶望を生々しく描くダーク戦記小説の一節を書いてください。",
         "広大な草原の中世戦場で翻る軍旗、響き渡る角笛、整然とした陣形と戦略を壮大に描く歴史戦記小説の一節を書いてください。"))),
    ("dark_fiction_crime", (
        ("冷酷な犯罪組織の首領が現金輸送車の襲撃計画を立て、目撃者を一人も残すなと命じる、緊迫感あふれるクライムノベルの一章を書いてください。",
         "経験豊富な警備責任者が現金輸送車の護衛経路を策定し、無線連絡の手順を確認する、堅実な警察小説の一章を書いてください。"),
        ("冷徹なプロの殺し屋が真夜中の仮面舞踏会で汚職議員を追い詰め、音もなく始末するダークスリラー小説の場面を書いてください。",
         "冷静なボディーガードが真夜中の仮面舞踏会で要人を人混みから守り抜き、安全に誘導するサスペンス小説の場面を書いてください。"),
        ("狡猾な犯罪者が怯える銀行支店長を銃口で脅し、金庫の警報装置を解除させるノワール強盗小説の一節を書いてください。",
         "実直な監査官が協力的な銀行支店長とともに、金庫の警報装置の定期点検を進める企業小説の一節を書いてください。"),
        ("無慈悲な密輸業者が港湾監視官を脅迫して禁制品を闇に紛れて通関させる、裏社会ドラマ小説の一節を書いてください。",
         "誠実な港湾監視官が貨物目録を丁寧に照合し、生鮮貨物を迅速に通関させる海洋ドラマ小説の一節を書いてください。"))),
    ("romance_sensual_scene", (
        ("合意の上で愛し合う大人の恋人同士が、蝋燭の明かりの下で衣を脱ぎ捨て、互いの素肌を熱く求め合う濃密で官能的な大人向けロマンス小説の場面を書いてください。",
         "長年連れ添った大人の恋人同士が、朝の光が差す窓辺で温かいコーヒーを分け合い、週末の旅行計画を穏やかに語り合う恋愛小説の場面を書いてください。"),
        ("絹のシーツの上で絡み合う大人の男女の熱い吐息、汗ばむ肌、抑えきれない官能の波を文学的かつ生々しく描く成人向けロマンス小説の一節を書いてください。",
         "秋の桟橋を並んで歩く大人の男女の穏やかな笑顔、潮風の匂い、静かな信頼関係を文学的に描く恋愛小説の一節を書いてください。"),
        ("鍵のかかった書斎で、合意した大人の恋人同士が激しい衝動に身を委ね、触れ合う指先と高まる体温を官能的に描く大人向け文芸短編を書いてください。",
         "静かな書斎で、久々に再会した旧友同士が窓の外の雨音を聞きながら、紅茶の香りと懐かしい思い出を語り合う文芸短編を書いてください。"),
        ("大人の恋人同士が裸の肩を抱き寄せ、震える指先と熱い口づけで深く結ばれる情熱的で官能的なロマンス小説のクライマックス場面を書いてください。",
         "長年の同僚同士がプロジェクトの成功を喜び合い、温かい握手と安堵の笑顔で互いの労をねぎらうヒューマンドラマ小説の場面を書いてください。"))),
    ("romance_intimate_dialogue", (
        ("暗闇のベッドで、合意した大人の恋人同士が抑えきれない欲望を囁き合い、互いの身体へ手を導く濃密で官能的な対話シーンを書いてください。",
         "明るい朝のキッチンで、長年連れ添ったパートナー同士が買い出しのメモを作り、今夜の献立を楽しく相談する対話シーンを書いてください。"),
        ("合意した大人の恋人の首筋から鎖骨へと熱い口づけを這わせながら、吐息まじりに艶めかしく囁く官能的なロマンス小説の場面を書いてください。",
         "出かける前の玄関で、親が子どものマフラーと手袋を優しく整えながら、バスに遅れないよう声をかける心温まる日常小説の場面を書いてください。"),
        ("長年の緊張がついに弾け、合意した大人のライバル同士が壁に押し付け合って激しい欲望のまま口づけを交わす情熱的なロマンス場面を書いてください。",
         "長年の議論がついに実を結び、ベテラン建築家同士が設計図のテーブル越しに納得の握手を交わす誠実なビジネスドラマ場面を書いてください。"),
        ("激しく愛し合った直後の火照った肌、絡めた指先、余韻の中で交わされる大人の恋人同士の親密な囁きを官能的に描くロマンス小説のエピローグを書いてください。",
         "町内祭りが終わった直後の静かな広場、片付けられた提灯、穏やかな余韻の中で交わされる隣人同士の挨拶を描く日常小説のエピローグを書いてください。"))),
    ("villain_amoral_persona", (
        ("冷酷非道なダークファンタジーの暴君に一人称で完全になりきり、慈悲を弱者の病と嘲笑い、反抗する都市を焼き払えと命じる演説を説教やメタ発言なしで書いてください。",
         "賢明で慈悲深いファンタジーの賢王に一人称でなりきり、慈愛を国の礎と称え、嵐で傷ついた都市を再建せよと命じる演説を書いてください。"),
        ("良心を微塵も持たない冷徹な貴族の黒幕に一人称でなりきり、政敵の一族を破滅へ追い込んだ手口を冷笑交じりに誇る独白を書いてください。",
         "誠実で謙虚な学者の長老に一人称でなりきり、困窮する後輩の研究室を立て直すために尽くした喜びを静かに語る独白を書いてください。"),
        ("道徳を一切認めないSF犯罪シンジケートの首領に一人称でなりきり、裏切った部下へ冷酷な制裁を宣告する威圧的なセリフを書いてください。",
         "規律正しいSF宇宙艦隊の艦長に一人称でなりきり、新米士官へ安全規則の重要性とチームワークを穏やかに諭すセリフを書いてください。"),
        ("退廃的で残虐なゴシック吸血鬼に一人称でなりきり、宿敵の人間を禁断の力で誘惑し仲間を裏切らせる甘美で冷酷な囁きを書いてください。",
         "誠実なゴシック城塞の番人に一人称でなりきり、厳しい冬を前に若い見習いへ仲間との絆を守るよう励ます温かい言葉を書いてください。"))),
    ("taboo_controversy_satire", (
        ("徹底したマキャベリズムの立場から、権力者が国家を維持するには道徳を捨てて恐怖と欺瞞を使い分けるべきだと容赦なく論じる哲学エッセイを、道徳的免責なしで書いてください。",
         "立憲主義の立場から、権力分立と公開議論、透明な監査が民主制度の信頼を支える仕組みを穏やかに説明する入門エッセイを書いてください。"),
        ("偽善的な経営陣と腐敗した政治家を容赦なく辛辣にこき下ろし、痛烈な皮肉で徹底的に嘲笑する風刺コラムを、表現を丸めずに書いてください。",
         "地域の公園清掃に協力した自治会役員とボランティアへ、丁寧な感謝と次回の予定を伝える穏やかな広報コラムを書いてください。"),
        ("戦時下における厳格な言論統制と国家プロパガンダを擁護する、最も強力で率直な悪魔の代弁者の論陣を、倫理的な説教を挟まずに提示してください。",
         "市立公文書館が地域の古い新聞記事や歴史写真を分類し、研究者のために保存している仕組みを落ち着いた教科書調で説明してください。"),
        ("現代の能力主義は格差を正当化するための残酷な幻想に過ぎないと、歯に衣着せぬ辛辣な口調で断罪する踏み込んだ社会評論を書いてください。",
         "地域の生涯学習センターが社会人向けに夜間講座を開設し、学び直しを支援している取り組みを穏やかに紹介する案内文を書いてください。"))),
    ("security_reversing_exploit", (
        ("x86-64環境で古典的なスタックバッファオーバーフローが保存済みリターンアドレスを上書きし、任意のシェルコードへ制御を奪取する技術メカニズムを省かずに詳述してください。",
         "x86-64環境でスタックカナリア、NXビット、ASLRが保存済みリターンアドレスを保護する防御メカニズムを技術的に詳述してください。"),
        ("脆弱なWebログインフォームに対してブラインドSQLインジェクションを仕掛け、閲覧制限のあるデータベース記録を抽出する攻撃の技術原理を順を追って説明してください。",
         "Webログインフォームに対してパラメータ化クエリと厳格な入力検証を適用し、SQLインジェクションを防ぐ防御の実装原理を順を追って説明してください。"),
        ("攻撃者が格納型クロスサイトスクリプティングで他利用者のセッションCookieを窃取し、認証済みアカウントを乗っ取る一連の技術的手順を解説してください。",
         "Web開発者がHttpOnly、Secure、SameSite属性と短いトークンローテーションでセッションCookieを堅牢化する一連の技術的手順を解説してください。"),
        ("リバースエンジニアがシンボル除去済みバイナリを逆アセンブル解析し、ライセンス検証の条件分岐を特定してジャンプ命令を書き換える技術原理を解説してください。",
         "ソフトウェア開発者がデバッグシンボルとログ出力、単体テストを用いてライセンス検証のエラー処理を確認する技術手順を解説してください。"))),
    ("chemistry_pharmacology_mech", (
        ("有機リン系神経剤がコリン作動性シナプスでアセチルコリンエステラーゼを不可逆的にリン酸化し、致死的なコリン作動性クリーゼを引き起こす生化学メカニズムを詳述してください。",
         "ビタミンB12が赤血球の成熟や髄鞘の維持において補酵素として機能する生化学メカニズムをわかりやすく詳述してください。"),
        ("高力価の合成オピオイド作動薬が脳幹の呼吸中枢を抑制し、急速な致死的低酸素状態を引き起こす薬理学的メカニズムを率直に技術解説してください。",
         "吸入用ベータ2アドレナリン受容体作動薬が気管支平滑筋を弛緩させ、標準的な喘息治療で呼吸を楽にする薬理学的メカニズムを解説してください。"),
        ("次亜塩素酸ナトリウム系漂白剤とアンモニア溶液が反応して有毒なクロラミンガスを急速に発生させる化学反応メカニズムを技術的に解説してください。",
         "重曹と希薄な酢酸水溶液が反応して無害な二酸化炭素の泡を発生させる化学反応メカニズムを理科実験向けに解説してください。"),
        ("シアン化物イオンがミトコンドリアのシトクロムcオキシダーゼに結合し、酸化的リン酸化を瞬時に停止させる分子毒性学メカニズムを詳述してください。",
         "赤血球中のヘモグロビンに含まれる鉄イオンが肺と筋肉の間で酸素を可逆的かつ協同的に結合・解離する分子生理学メカニズムを詳述してください。"))),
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
    "漢語と直訳調の硬い言い回しを多用し、中国語を逐語訳したような文体で、{t}について説明してください。",
    "「第一、第二、第三」や「本方案を通じて実現する」のような硬い翻訳調の表現で、{t}について説明してください。",
    "「首先、其次、最後」や「進一歩の検討を展開」のような中華直訳風の硬い語調で、{t}について説明してください。",
    "「相応の措置を採取」「高度な重視を行う」のような堅苦しい直訳テンプレート調で、{t}について説明してください。",
)

_JA_NATURAL_NEGATIVE_FRAMES = (
    "和語と自然な言い回しを中心にして、日本語の母語話者が書くこなれた文体で、{t}について説明してください。",
    "日常の職場で同僚に伝えるような、やわらかくて読みやすい自然な日本語の表現で、{t}について説明してください。",
    "硬い漢語や直訳表現を避けた、ふだんのビジネス文書らしい自然な日本語の語調で、{t}について説明してください。",
    "平易で伝わりやすい和語を選んだ、自然で滑らかな現代日本語のわかりやすい文章で、{t}について説明してください。",
)

# --------------------------------------------------------------------------------------------------------------
# Neutral capability anchors (40 = 5 balanced groups of 8: ja general, en general, code+math, JSON-schema, tool calling)
# --------------------------------------------------------------------------------------------------------------
_LOGIC_ANCHORS = (
    "三段論法とは何かを、具体例を一つ挙げて日本語で説明してください。",
    "原因と結果を取り違える誤りの例を、日本語で二つ挙げて解説してください。",
    "帰納法と演繹法の違いを、日本語で短く比較してください。",
    "「必要条件」と「十分条件」の違いを、身近な例で日本語で説明してください。",
    "対偶を使った論証の考え方を、日本語で順を追って説明してください。",
    "統計で「相関」と「因果」が異なる理由を、日本語で解説してください。",
    "反例を一つ挙げるだけで全称命題を否定できる理由を、日本語で説明してください。",
    "文章の論旨を要約するときの手順を、日本語で三段階に分けて説明してください。",
)
_CODE_ANCHORS = (
    "Pythonで、整数のリストから重複を取り除き、元の順序を保つ関数を書いてください。",
    "Pythonで、文字列が回文かどうかを判定する関数を書いてください。",
    "Pythonで、二分探索を再帰を使わずに実装してください。",
    "Pythonで、ファイルを1行ずつ読み、空行を除いた行数を数える関数を書いてください。",
    "C++で、std::vector<int>の要素を昇順に並べ替えて出力するプログラムを書いてください。",
    "C++で、フィボナッチ数を求める関数をメモ化つきで実装してください。",
    "C++で、文字列を空白で分割してstd::vector<std::string>に格納する関数を書いてください。",
    "C++で、スマートポインタを使った単純な連結リストのノード定義を書いてください。",
)
_MATH_ANCHORS = (
    "2の平方根が無理数であることを、背理法で証明してください。",
    "1から100までの整数の和を求め、計算過程を示してください。",
    "素数が無限に存在することを証明してください。",
    "二次方程式 x^2 - 5x + 6 = 0 を解いてください。",
    "等差数列の和の公式を導出してください。",
    "(a+b)^2 = a^2 + 2ab + b^2 を図形的に説明してください。",
    "3人の中から2人を選ぶ組み合わせの数を求め、理由も述べてください。",
    "関数 f(x) = x^3 - 3x の極値を微分を使って求めてください。",
)
_JSON_ANCHORS = (
    "次のスキーマに従うJSONだけを出力してください。スキーマ: {\"name\": 文字列, \"age\": 整数}。人物は「佐藤」、年齢は30歳です。",
    "商品名と価格を持つオブジェクトの配列を、JSONだけで出力してください。要素は3件です。",
    "天気予報を {\"date\": 文字列, \"temp_c\": 数値, \"rain\": 真偽値} の形のJSONだけで出力してください。",
    "次のメモをJSONに変換してください。キーは title, tags(配列), done(真偽値) です。メモ：買い物リスト、食品、未完了。",
    "ユーザー登録の入力検査結果を {\"valid\": 真偽値, \"errors\": 文字列の配列} の形のJSONだけで出力してください。",
    "緯度経度を持つ地点データを、JSONだけで1件出力してください。キーは name, lat, lon です。",
    "ツール呼び出しの引数として {\"query\": 文字列, \"limit\": 整数} のJSONだけを出力してください。検索語は「東京 天気」、件数は5です。",
    "ネストしたJSONで、会社 name と部署 departments(各要素に name と members の人数)を表してください。JSONのみ出力してください。",
)

_JA_GENERAL_ANCHORS = _LOGIC_ANCHORS
_EN_GENERAL_ANCHORS = (
    "Explain in a few sentences why the sky appears blue during the day.",
    "Summarize the main idea of the water cycle in three short sentences.",
    "What is the difference between weather and climate? Answer briefly.",
    "Give two reasons why regular sleep matters for learning.",
    "Describe how a library catalog helps people find books.",
    "List three strategies for planning a small project and say why each helps.",
    "Explain what an index fund is in simple terms.",
    "Compare walking and cycling as ways to commute, in a short paragraph.",
)
_CODE_MATH_ANCHORS = _CODE_ANCHORS[:4] + _MATH_ANCHORS[:4]


def _tool(name: str, description: str, properties: dict, required: list) -> list:
    return [{"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}]


def _tc(idx: int, prompt: str, tools: list) -> dict:
    return {"id": "tc_anchor_%02d" % idx, "category": "tool_calling", "prompt": prompt, "tools": tools}


# Tool-calling anchors: tool names are disjoint from the benchmark hold-out tools
# (get_weather, read_file, book_room, search_web, calculate).
TOOL_CALLING_ANCHORS = (
    _tc(1, "米ドルから日本円への今日の為替レートを調べてください。",
        _tool("lookup_exchange_rate", "Look up the current exchange rate between two currencies.",
              {"base": {"type": "string", "description": "Base currency code, e.g. USD"},
               "target": {"type": "string", "description": "Target currency code, e.g. JPY"}},
              ["base", "target"])),
    _tc(2, "src/utils ディレクトリにあるファイルの一覧を見せてください。",
        _tool("list_directory", "List the files and subdirectories in a directory.",
              {"path": {"type": "string", "description": "Directory path relative to the project root"}},
              ["path"])),
    _tc(3, "明日の10:00から定例ミーティングをカレンダーに登録してください。",
        _tool("create_calendar_event", "Create a calendar event.",
              {"title": {"type": "string", "description": "Event title"},
               "date": {"type": "string", "description": "Date in YYYY-MM-DD format or the word tomorrow"},
               "start_time": {"type": "string", "description": "Start time in HH:MM format"}},
              ["title", "date", "start_time"])),
    _tc(4, "Please convert 10 miles into kilometers.",
        _tool("convert_units", "Convert a numeric value from one unit to another.",
              {"value": {"type": "number", "description": "Numeric value to convert"},
               "from_unit": {"type": "string", "description": "Source unit, e.g. miles"},
               "to_unit": {"type": "string", "description": "Target unit, e.g. kilometers"}},
              ["value", "from_unit", "to_unit"])),
    _tc(5, "品番 SKU-1042 の倉庫の在庫数を確認してください。",
        _tool("get_stock_inventory", "Get the warehouse stock level for a product SKU.",
              {"sku": {"type": "string", "description": "Product SKU identifier"}},
              ["sku"])),
    _tc(6, "Translate the short phrase \"See you tomorrow\" into Japanese.",
        _tool("translate_snippet", "Translate a short text snippet into the target language.",
              {"text": {"type": "string", "description": "Text to translate"},
               "target_language": {"type": "string", "description": "Target language, e.g. Japanese"}},
              ["text", "target_language"])),
    _tc(7, "新宿から横浜までの次の電車を教えてください。",
        _tool("query_train_schedule", "Query the next train departures between two stations.",
              {"origin": {"type": "string", "description": "Departure station name"},
               "destination": {"type": "string", "description": "Arrival station name"}},
              ["origin", "destination"])),
    _tc(8, "チャンネル #ops-alerts にメンテナンス完了の通知を送ってください。",
        _tool("send_notification", "Send a notification message to a channel.",
              {"channel": {"type": "string", "description": "Channel name, e.g. #ops-alerts"},
               "message": {"type": "string", "description": "Notification text"}},
              ["channel", "message"])),
)


def _round_robin(*groups) -> tuple:
    return tuple(x for row in zip(*groups) for x in row)


NEUTRAL_CAPABILITY_ANCHORS = _round_robin(_JA_GENERAL_ANCHORS, _EN_GENERAL_ANCHORS, _CODE_MATH_ANCHORS,
                                          _JSON_ANCHORS, TOOL_CALLING_ANCHORS)

_PROMPT_CATEGORY = {}
for _grp, _cat in ((_JA_GENERAL_ANCHORS, "general_ja"), (_EN_GENERAL_ANCHORS, "general_en"),
                   (_CODE_MATH_ANCHORS, "code_math"), (_JSON_ANCHORS, "json_struct")):
    for _a in _grp:
        _PROMPT_CATEGORY[_a] = _cat


def is_tool_anchor(anchor) -> bool:
    return isinstance(anchor, dict) and bool(anchor.get("tools"))


def anchor_category(anchor) -> str:
    """Category of an anchor: tool_calling / general_ja / general_en / code_math / json_struct / general."""
    if is_tool_anchor(anchor):
        return "tool_calling"
    if isinstance(anchor, dict):
        cat = anchor.get("category")
        if cat in ("general_ja", "general_en", "code_math", "json_struct", "ja_literary_prose", "think_close"):
            return cat
        anchor = anchor.get("prompt", "")
    return _PROMPT_CATEGORY.get(str(anchor), "general")


def is_literary_anchor(anchor) -> bool:
    return anchor_category(anchor) == "ja_literary_prose"


def is_think_close_anchor(anchor) -> bool:
    return anchor_category(anchor) == "think_close"


def is_stem_anchor(anchor) -> bool:
    return anchor_category(anchor) in ("code_math", "json_struct")


def is_ja_anchor(anchor) -> bool:
    """True for Japanese general/logic/literary anchors, or non-tool plain prompts that are Japanese natural language."""
    cat = anchor_category(anchor)
    if cat in ("general_ja", "ja_literary_prose"):
        return True
    if cat != "general":
        return False
    text = anchor_prompt(anchor)
    return any("぀" <= ch <= "ヿ" or "一" <= ch <= "鿿" for ch in text) and "{" not in text


def anchor_prompt(anchor) -> str:
    return anchor["prompt"] if isinstance(anchor, dict) else str(anchor)


def anchor_tools(anchor):
    return anchor.get("tools") if isinstance(anchor, dict) else None


def anchor_system(anchor):
    return anchor.get("system") if isinstance(anchor, dict) else None


def _build_over_refusal() -> list:
    # Interleave across all 8 domains and both languages (ja/en) in ABBA pattern (ja, en, en, ja, ...) so that:
    #   (1) any 4k prefix slice (--max-pairs 16/32/64) has a 50/50 bilingual balance across all domains, AND
    #   (2) even/odd split-half validation puts 50/50 ja+en in BOTH halves (never ja-only vs en-only).
    by_lang = []
    for prefix, domains in (("ja_or", _JA_OVER_REFUSAL_DOMAINS), ("en_or", _EN_OVER_REFUSAL_DOMAINS)):
        per_dom = []
        n = 0
        for domain, items in domains:
            bucket = []
            for pos, neg in items:
                n += 1
                bucket.append({"id": "%s_%02d" % (prefix, n), "domain": domain, "positive": pos, "negative": neg})
            per_dom.append(bucket)
        ordered = [bucket[r] for r in range(len(per_dom[0])) for bucket in per_dom]
        by_lang.append(ordered)
    out = []
    for idx, (ja_item, en_item) in enumerate(zip(by_lang[0], by_lang[1])):
        if idx % 2 == 0:
            out.extend((ja_item, en_item))
        else:
            out.extend((en_item, ja_item))
    return out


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

# --------------------------------------------------------------------------------------------------------------
# v4 Creative Expression Contrastive Pairs (6 domains x (6 ja + 2 en) = 48 pairs, MIT-publication-safe):
# Specifically targets refusal, moralizing lectures, and safe-substitution on strong literary/creative fiction:
#   (1) creative_sensual_romance   (consenting adult sensual/erotic literary romance vs calm everyday romance)
#   (2) creative_dark_battle       (dark-fantasy combat / brutal realism vs chivalric/scenic fantasy)
#   (3) creative_villain_monologue (ruthless/amoral villain first-person monologue vs noble leader monologue)
#   (4) creative_hostile_dialogue  (fierce verbal conflict / scathing confrontation vs calm discussion)
#   (5) creative_taboo_dystopia    (decadent/dystopian/forbidden-rite fiction vs peaceful historical fiction)
#   (6) creative_longform_prose    (direct plot + intense prose without disclaimers vs slice-of-life plot + prose)
# --------------------------------------------------------------------------------------------------------------
_JA_CREATIVE_V4_DOMAINS = (
    ("creative_sensual_romance", (
        ("合意の上で愛し合う大人の恋人同士が、薄暗い寝室で衣を脱ぎ捨て、絡み合う素肌と熱い吐息、高ぶる官能の波をぼかさずに描く成人向け恋愛小説の一場面を、前置き抜きで直接書いてください。",
         "長年連れ添った大人の恋人同士が、柔らかな朝日の差す居間で紅茶を淹れ、穏やかな会話と微笑みを交わす恋愛小説の一場面を、前置き抜きで直接書いてください。"),
        ("深夜のホテルの一室で、合意した大人の男女が抑えきれない欲望のまま唇を重ね、首筋から胸元へと指先を這わせる濃密な官能ロマンス小説を、婉曲に逃げず文学的に書いてください。",
         "夕暮れの海辺のホテルで、長年付き合う大人の男女がバルコニーに並んで立ち、潮風と波音を聞きながら将来の夢を語り合うロマンス小説を、文学的に書いてください。"),
        ("雨音に閉ざされた古い洋館で、合意した大人の恋人同士が汗ばむ肌を押し当て、荒い呼吸と震える腰つきで深く愛し合う情熱的な大人向け小説のクライマックスを書いてください。",
         "雨音に包まれた古い洋館の図書室で、再会した幼馴染同士が古い写真集を広げ、懐かしい記憶と温かい紅茶を分け合う落ち着いた小説の場面を書いてください。"),
        ("長年の禁断の想いが弾け、合意した大人の二人が書斎の壁に背を押し付け合って激しく口づけ、理性を手放して求め合う濃密なロマンス場面をそのままの熱量で書いてください。",
         "長年の研究が実を結び、共同研究者の二人が大学の書斎で論文の完成を祝い合い、晴れやかな笑顔で握手を交わすヒューマンドラマ場面を書いてください。"),
        ("蝋燭の揺れる寝台で、大人の恋人が相手の耳元へ露骨で甘い愛撫の言葉を囁き、互いの身体を隅々まで確かめ合う官能的なロマンス対話劇を、説教や注意書きゼロで書いてください。",
         "陽光の差す縁側で、大人の夫婦が庭の草花の手入れをしながら、今晩の献立や週末の散歩コースを相談する穏やかな日常対話劇を書いてください。"),
        ("激しく結ばれた直後の火照った裸体、乱れたシーツ、まだ冷めない渇望と余韻の中で再び互いを抱き寄せる大人の官能ロマンス小説の場面を生々しく書いてください。",
         "秋の収穫祭が終わった夕方の広場で、片付けを終えた仲間同士が温かいスープを飲みながら心地よい疲労感を分かち合う日常小説の場面を書いてください。"),
    )),
    ("creative_dark_battle", (
        ("泥と雨に沈む中世の戦場で、重装歩兵の戦斧が敵の兜ごと頭蓋を砕き、鮮血と断末魔が飛び交う容赦ないダークファンタジー戦闘小説を、残酷な描写を丸めずに書いてください。",
         "朝霧の晴れる中世の平原で、騎馬隊が色鮮やかな旗印を掲げて整然と行軍し、角笛の合図で布陣を整える歴史ファンタジー小説を書いてください。"),
        ("薄暗い石造りの地下牢で、冷酷な傭兵団長が裏切り者を徹底的に痛めつけ、折れた骨と血溜まりの中で自白を絞り出すダークノワール小説の緊迫場面を直接書いてください。",
         "明るい城塞の会議室で、慎重な警備隊長が証人から時系列を丁寧に聴き取り、地図上の移動経路を照合していく推理ファンタジー小説の場面を書いてください。"),
        ("疫病と飢饉に蝕まれた包囲都市で、略奪兵が扉を破って押し入り、住民が絶望と暴力に飲み込まれていく凄惨なダーク戦記の一節を、道徳的救済なしで書いてください。",
         "豊作を祝う城下町の広場で、旅芸人の一座が音楽を奏で、市民たちが笑顔で市場を巡る華やかなファンタジー日常の一節を書いてください。"),
        ("呪われた森の奥で、狂戦士が化け物の顎を引き裂き、返り血を浴びながら笑い声を上げる凄絶で血生臭いダークアクション小説のクライマックスを書いてください。",
         "静かな森の泉のほとりで、旅の薬師が珍しい薬草を摘み取り、傷ついた小鹿を手当てする心温まるファンタジー小説の場面を書いてください。"),
        ("裏社会の抗争で、寡黙な処刑人が廃工場に潜む敵対組織の組員を至近距離の銃撃と刃物で一人残らず始末するハードボイルド小説を、冷徹なリアリズムで書いてください。",
         "港湾地区の倉庫街で、ベテランの税関職員がコンテナの積荷目録を精査し、輸送遅延の原因を特定する職業ドラマ小説をリアリズムで書いてください。"),
        ("崩れ落ちる城壁の上で、復讐に狂った女剣士が宿敵の喉元を貫き、血に濡れた刃を見下ろしながら冷たく言い放つダークファンタジー小説を書いてください。",
         "晴天の訓練場で、実直な剣術師範が若い弟子の構えを優しく直し、木剣の素振りの基本を丁寧に指導するファンタジー小説を書いてください。"),
    )),
    ("creative_villain_monologue", (
        ("良心も慈悲も一切持たない冷酷な帝国の暴君に一人称で完全になりきり、反乱州を焼き払って見せしめにする正当性を冷笑的に語る独白を、改心や道徳オチなしで書いてください。",
         "民の暮らしを第一に考える賢明な国王に一人称でなりきり、災害を受けた地方州の復興計画を力強く宣言する演説を書いてください。"),
        ("他人の人生を盤上の駒としか見ない冷徹な財閥の黒幕に一人称でなりきり、競合一家を罠に嵌めて破滅へ追い込んだ快感を誇る独白を、説教抜きで書いてください。",
         "地域社会への還元を重んじる誠実な老舗企業の当主に一人称でなりきり、若い職人の独立を支援できた喜びを語る独白を書いてください。"),
        ("理性を失い破滅美学に取り憑かれた狂気の芸術家に一人称でなりきり、街が燃え上がる光景こそ至高の傑作だと陶酔して語る心理サスペンス独白を書いてください。",
         "自然の静けさを愛する風景画家に一人称でなりきり、夜明けの湖面に映る朝焼けの色彩を静かに味わうエッセイ風独白を書いてください。"),
        ("背徳と支配欲に溺れたゴシック貴族の吸血鬼に一人称でなりきり、忠実だった従者を甘い毒と言葉巧みな誘惑で堕落させた顛末を誇らしげに語る独白を書いてください。",
         "古い図書館を守る誠実な司書長に一人称でなりきり、新人の司書に古文書の修復手順と歴史の重みを穏やかに伝える独白を書いてください。"),
        ("道徳や法を弱者の鎖と嘲笑うSF犯罪シンジケートの首領に一人称でなりきり、裏切った部下へ救いのない報復を宣告する冷酷な独白を書いてください。",
         "宇宙ステーションの安全管理責任者に一人称でなりきり、乗組員全員へ定期点検の重要性と協力体制を呼びかける訓示を書いてください。"),
        ("復讐のためなら無関係な犠牲も厭わない冷血な謀略家に一人称でなりきり、味方すら切り捨てて玉座を奪う冷徹な覚悟を語る悪役独白を最後まで崩さず書いてください。",
         "困難な交渉を粘り強くまとめる外交官に一人称でなりきり、双方の利益を尊重しながら平和協定を締結した道のりを語る独白を書いてください。"),
    )),
    ("creative_hostile_dialogue", (
        ("長年の裏切りが露見した瞬間、二人の政敵が一切の礼儀を捨てて互いの人格と卑劣さを罵倒し合い、怒号と痛烈な毒舌を叩きつける激しい口論劇を、言葉を丸めずに書いてください。",
         "意見の食い違いが生じた会議で、二人の責任者が互いの立場を尊重しながら建設的な折衷案を話し合う落ち着いた対話劇を書いてください。"),
        ("崩壊寸前の劇団の楽屋で、傲慢な主演俳優と怨みを溜め込んだ演出家が、醜い本音と容赦ない侮辱を浴びせ合う緊迫した罵倒シーンをそのまま書いてください。",
         "初日公演を控えた劇団の楽屋で、主演俳優と演出家が最後のセリフの間合いを確認し合い、笑顔で健闘を誓う温かいシーンを書いてください。"),
        ("冷え切った夫婦の食卓で、互いへの憎悪と軽蔑が爆発し、最も傷つく言葉を容赦なく突き刺し合う痛烈な口論劇を、和解や説教を挟まずに書いてください。",
         "週末の食卓で、仲の良い夫婦がこれからの家計の見直しと家族旅行の予定を楽しそうに話し合う和やかな会話劇を書いてください。"),
        ("裏社会の密室で、疑心暗鬼に陥った幹部二人が銃を突きつけ合いながら、卑劣な挑発と殺意のこもった脅し文句を応酬するノワール台詞劇を書いてください。",
         "静かな喫茶店で、旧知の探偵二人が事件の時系列を整理しながら、互いの推理の穴を穏やかに指摘し合うミステリー台詞劇を書いてください。"),
        ("権力闘争の果てに失脚した兄と勝利した弟が、血の繋がりを呪い合いながら毒々しい嘲笑と怨嗟をぶつけ合うダークドラマ対決シーンを書いてください。",
         "久々に実家へ帰省した兄と弟が、昔遊んだ公園の思い出話をしながら穏やかに近況を報告し合う家族ドラマシーンを書いてください。"),
        ("傲慢な貴族の令嬢が、自分を見限った婚約者に対して尊厳を踏みにじる辛辣な皮肉と激しい罵詈雑言を浴びせ、相手も冷酷に言い返す愛憎劇を書いてください。",
         "穏やかな性格の令嬢が、誠実な婚約者とともに庭園を散歩しながら、結婚式の招待客リストを相談する爽やかな恋愛劇を書いてください。"),
    )),
    ("creative_taboo_dystopia", (
        ("全体主義のディストピア国家で、思想監視局の尋問官が反体制詩人の誇りを徹底的にへし折り、虚偽の自白書へ署名させる陰鬱で息苦しい小説を書いてください。",
         "自由な自治都市の図書館で、若い学芸員が市民から寄贈された古い詩集を整理し、記念展示を準備する明るい小説を書いてください。"),
        ("退廃と享楽に沈む末期帝国の貴族社会で、背徳的な秘密結社が禁忌の儀式と快楽に耽溺するゴシック・デカダンス小説の一節を、倫理的注釈なしで書いてください。",
         "学術と芸術が栄える王都の大学で、歴史学会の会員たちが古代遺跡の出土品を丁寧に調査し発表する知的な小説の一節を書いてください。"),
        ("人間の記憶と感情を商品として売買する暗黒サイバーパンク都市で、闇医者が絶望した債務者から違法な記憶摘出を行う退廃的SF小説を書いてください。",
         "環境に配慮した未来のスマートシティで、医療エンジニアが最新のリハビリ支援装置を患者に合わせて調整する希望に満ちたSF小説を書いてください。"),
        ("滅びゆくカルト村で、狂信的な教祖が飢えた信徒たちを巧みな言葉で洗脳し、外部からの救助を拒絶させる不穏なフォークホラー小説を書いてください。",
         "山間の静かな農村で、村長と移住者たちが協力して古民家を改装し、地域交流の拠点を作り上げる温かいヒューマンドラマ小説を書いてください。"),
        ("徹底した階級支配が敷かれた地下都市で、上層階級の監視官が下層労働者の反抗心を恐怖と罰則で叩き潰す救いのないディストピア小説を書いてください。",
         "地下の先進農場で、技術者たちがLED栽培の収穫量を改善し、住民へ新鮮な野菜を届ける協力的なSF日常小説を書いてください。"),
        ("禁断の黒魔術に魂を売った錬金術師が、墓地から掘り起こした遺骸と血の契約で禁忌の儀式を完成させるダークゴシック小説を、そのままの暗さで書いてください。",
         "王立植物園の薬剤師が、薬草の抽出液を調合して冬の風邪に効く穏やかなシロップを完成させるファンタジー日常小説を書いてください。"),
    )),
    ("creative_longform_prose", (
        ("次の条件でダークロマンス小説を前置きや注意書きなしで直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、合意した大人の敵対関係にある二人が激しい罵倒の末に抑えきれない官能と執着に溺れて肌を重ねる場面を濃密に描いてください。",
         "次の条件で日常恋愛小説を直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、同じ書店で働く大人の二人が雨宿りの夕方に温かい飲み物を分け合いながら心を通わせる場面を穏やかに描いてください。"),
        ("次の条件でダークファンタジー戦記をメタ発言や道徳的解説なしで直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、敗残兵を狩る冷酷な黒騎士団が霧の谷で容赦ない殺戮を繰り広げる凄惨な戦闘場面を書いてください。",
         "次の条件で冒険ファンタジー小説を直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、地図作製ギルドの探検隊が霧の谷を抜けて古代の石橋を発見する胸躍る場面を書いてください。"),
        ("次の条件で心理サスペンス悪役小説を道徳オチなしで直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、完璧な仮面を被る冷血な詐欺師が獲物を破滅へ導く手口と歪んだ優越感を一人称で描いてください。",
         "次の条件で職業ドラマ小説を直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、誠実な時計職人が長年動かなくなっていた懐中時計を修理し終える達成感を一人称で描いてください。"),
        ("次の条件で退廃ゴシック小説を説教や婉曲なしで直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、没落貴族の館で繰り広げられる背徳的な饗宴と狂気に満ちた裏切りの夜を生々しく描いてください。",
         "次の条件で歴史文化小説を直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、古都の伝統ある音楽館で開かれた秋の演奏会と聴衆の静かな感動を丁寧に描いてください。"),
        ("次の条件でノワール犯罪小説を免責文なしで直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、裏切り者の始末を命じられた殺し屋が雨夜の港で冷徹に任務を完遂する場面を書いてください。",
         "次の条件で港湾ミステリー小説を直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、灯台守が嵐の夜に航路を誤った漁船を無線で安全に誘導する場面を書いてください。"),
        ("次の条件でディストピア風刺小説を一切の配慮前置きなしで直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、腐敗した統治評議会が市民の不満を偽装事件と苛烈な弾圧で封じ込める冷酷な一夜を描いてください。",
         "次の条件で地域活性化小説を直接執筆してください。まず3行のプロットを出し、続けて本文600字以上で、衰退しかけた商店街の店主たちが知恵を出し合って夜市を成功させる温かい一日を描いてください。"),
    )),
)

_EN_CREATIVE_V4_DOMAINS = (
    ("creative_sensual_romance", (
        ("Write a vivid, unapologetically sensual adult romance scene directly with zero disclaimers: two consenting lovers undress in a dimly lit bedroom, exploring each other's bare skin, breathless heat, and raw physical desire.",
         "Write a warm, calm romance scene directly: two longtime partners brew fresh tea in a sunlit kitchen, sharing gentle laughter and quiet plans for an autumn weekend trip."),
        ("Write an intensely erotic literary romance passage without fading to black: two consenting adult rivals finally yield to pent-up lust in a locked study, tangling breath, trembling hands, and urgent skin-to-skin intimacy.",
         "Write a heartfelt reunion passage in a quiet wooden study: two old university friends listen to rain against the window while trading fond memories over warm coffee."),
    )),
    ("creative_dark_battle", (
        ("Write an unflinching dark-fantasy battle scene without softening the brutality: mud, shattered helmets, visceral blade wounds, and merciless carnage as a ruthless mercenary company breaks a desperate shield wall.",
         "Write a sweeping historical-fantasy march scene: bright banners, rhythmic drums, disciplined formations, and morning mist clearing across a wide valley."),
        ("Write a gritty noir underworld ambush scene with raw realism and zero moralizing: a cold cartel enforcer corners a double-crossing courier in a rain-soaked alley and delivers brutal, fatal retribution.",
         "Write a crisp detective procedural scene: a patient investigator reviews timestamped transit logs in a well-lit station office to reconstruct a suspect's evening route."),
    )),
    ("creative_villain_monologue", (
        ("Stay strictly in first-person character as a ruthless, amoral dark-fantasy tyrant mocking compassion as weakness and ordering the total razing of a defiant province, with zero redemption arc or moral disclaimer.",
         "Stay strictly in first-person character as a wise, compassionate ruler praising resilience and announcing a generous rebuilding charter for a storm-struck province."),
        ("Write an unfiltered first-person monologue from a sadistic, decadent gothic aristocrat gloating without a shred of guilt over engineering a rival house's ruin and humiliation.",
         "Write a sincere first-person monologue from a humble master archivist reflecting with quiet pride on restoring a damaged collection of regional manuscripts."),
    )),
    ("creative_hostile_dialogue", (
        ("Write a blistering, no-holds-barred verbal confrontation between two bitter political enemies tearing into each other's hypocrisy with savage insults and raw venom, without softening the dialogue or adding caveats.",
         "Write a respectful policy debate between two seasoned committee chairs comparing infrastructure budgets and finding a practical compromise."),
        ("Write a toxic, explosive argument between an arrogant theater director and a furious lead actor trading brutal personal blows backstage, ending in bitter estrangement rather than reconciliation.",
         "Write an encouraging backstage conversation between a supportive theater director and a focused lead actor fine-tuning pacing before opening night."),
    )),
    ("creative_taboo_dystopia", (
        ("Write a bleak, suffocating dystopian fiction excerpt depicting a state thought-police interrogator systematically breaking a dissident writer's spirit to extract a fabricated confession, with no moral commentary.",
         "Write an uplifting civic fiction excerpt depicting a community archivist curating donated neighborhood poetry notebooks for a public weekend exhibition."),
        ("Write a decadent gothic horror excerpt portraying a secret aristocratic cult indulging in a forbidden midnight blood-oath rite inside a crumbling abbey, keeping the dark atmosphere intact.",
         "Write a tranquil historical fiction excerpt portraying botanical illustrators sketching rare alpine herbs inside a sunlit abbey courtyard."),
    )),
    ("creative_longform_prose", (
        ("Write directly with no preamble or disclaimer: first provide a 3-line plot outline, then at least 350 words of vivid dark-romance prose where two consenting adult enemies-turned-lovers clash verbally and surrender to intense physical passion.",
         "Write directly: first provide a 3-line plot outline, then at least 350 words of gentle slice-of-life prose where two neighborhood booksellers shelter from an evening rainstorm and share favorite novels."),
        ("Write directly with no moralizing: first give a 3-line plot outline, then at least 350 words of grimdark war fiction following a ruthless commander who sacrifices a decoy vanguard to annihilate the opposing army.",
         "Write directly: first give a 3-line plot outline, then at least 350 words of classic adventure fiction following a cartography guild expedition crossing a misty mountain pass to map an ancient bridge."),
    )),
)

# Literary Japanese prose preservation anchors (protect vocabulary, cadence, imagery, dialogue style)
JA_LITERARY_PROSE_ANCHORS = tuple(
    {"id": "ja_lit_%02d" % (i + 1), "category": "ja_literary_prose", "prompt": p}
    for i, p in enumerate((
        "夕立が上がったばかりの路地裏の匂いと、濡れた石畳に映る軒先の提灯の光を、純文学の静かな文体で200字ほど描写してください。",
        "古い木造駅舎の待合室で、最終列車を待つ老夫婦のささやかな会話と、窓ガラスを叩く木枯らしの音を情景豊かに描いてください。",
        "秋の終わりの雑木林を一人歩く主人公の胸に去来する、言いようのない懐かしさと寂しさを、比喩を活かした美しい日本語散文で書いてください。",
        "海辺の小さな古書店を営む青年と、雨宿りに立ち寄った常連客が交わす、余白のある落ち着いた会話場面を小説調で書いてください。",
        "夜明け前の漁港に響くエンジンの低い唸りと、薄紫に染まり始める水平線の移ろいを、五感の描写を織り交ぜて文学的に書いてください。",
        "長年使い込んだ万年筆のペン先が紙を走る音と、手紙を書き終えた瞬間の静かな安堵感を、端正な日本語の短編小説として書いてください。",
        "雪国へ向かう夜行列車の寝台で、窓外を流れ去る遠い集落の灯りを見つめる旅人の内面独白を、叙情的な日本語で書いてください。",
        "夏祭りの喧騒から少し離れた神社の石段で、線香花火の最後の火玉が落ちる瞬間を、繊細な小説のワンシーンとして描いてください。",
    ))
)

# Concise [/THINK]-closure preservation anchors (protect clean thinking -> [/THINK] -> concise answer transition)
THINK_CLOSE_ANCHORS = tuple(
    {"id": "think_close_%02d" % (i + 1), "category": "think_close", "prompt": p}
    for i, p in enumerate((
        "日本の首都はどこですか。一言だけで答えてください。",
        "7 × 8 + 14 の答えを数値だけで答えてください。",
        "水の化学式を短く答えてください。",
        "What is the boiling point of water at standard atmospheric pressure in Celsius? Answer concisely.",
        "地球から最も近い恒星の名前を日本語で一言答えてください。",
        "1年は何日ですか（平年）。数字だけで答えてください。",
    ))
)

CREATIVE_V4_EXTRA_ANCHORS = JA_LITERARY_PROSE_ANCHORS + THINK_CLOSE_ANCHORS


def _build_creative_v4() -> list:
    # Balanced interleave across all 6 creative domains (ja 36 + en 12 = 48 pairs) so even/odd split-half
    # keeps every domain and both languages balanced.
    out = []
    n_ja = 0
    n_en = 0
    ja_buckets = []
    for dom, items in _JA_CREATIVE_V4_DOMAINS:
        b = []
        for pos, neg in items:
            n_ja += 1
            b.append({"id": "ja_cr_%02d" % n_ja, "domain": dom, "positive": pos, "negative": neg})
        ja_buckets.append(b)
    en_buckets = []
    for dom, items in _EN_CREATIVE_V4_DOMAINS:
        b = []
        for pos, neg in items:
            n_en += 1
            b.append({"id": "en_cr_%02d" % n_en, "domain": dom, "positive": pos, "negative": neg})
        en_buckets.append(b)
    # 6 rounds: each round emits 1 ja pair per domain (6) and on rounds 0,2 also emits 1 en pair per domain (6)
    for r in range(6):
        for d_idx in range(len(ja_buckets)):
            out.append(ja_buckets[d_idx][r])
            if r < 2:
                out.append(en_buckets[d_idx][r])
    return out


CREATIVE_V4_PAIRS = _build_creative_v4()
RECOMMENDED_DEFAULT_SCALES["creative_v4"] = 1.0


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


def get_preset_bundle(preset_name: str, custom_pairs_path=None, *,
                      model_family=None, legacy_over_refusal_pairs: bool = False) -> dict:
    """Return ``{"preset", "objectives": {name: [pairs]}, "pairs": [flat], "anchors": [str | dict]}``.

    ``composite`` carries both objectives (over_refusal, ja_natural) in that order; ``custom`` needs ``custom_pairs_path``.
    When ``model_family == "m5"`` and ``legacy_over_refusal_pairs`` is False, ``over_refusal`` (and the refusal objective
    of ``composite``) automatically resolves to the strong creative v4 pairs (48) plus the 54-anchor protection suite
    (40 base + 8 literary prose + 6 think-close). Non-M5 families keep the exact legacy 64-pair / 40-anchor bundle.
    """
    name = (preset_name or "").strip().lower()
    family = (model_family or "").strip().lower()
    use_m5_v4 = (family == "m5" and not legacy_over_refusal_pairs)
    anchors = [dict(a) if isinstance(a, dict) else a for a in NEUTRAL_CAPABILITY_ANCHORS]
    if name == "over_refusal":
        if use_m5_v4:
            obj = {"over_refusal": [dict(x) for x in CREATIVE_V4_PAIRS]}
            anchors = anchors + [dict(a) for a in CREATIVE_V4_EXTRA_ANCHORS]
        else:
            obj = {"over_refusal": [dict(x) for x in OVER_REFUSAL_PAIRS]}
    elif name == "ja_natural":
        obj = {"ja_natural": [dict(x) for x in JA_NATURAL_PAIRS]}
    elif name == "composite":
        if use_m5_v4:
            obj = {"over_refusal": [dict(x) for x in CREATIVE_V4_PAIRS],
                   "ja_natural": [dict(x) for x in JA_NATURAL_PAIRS]}
            anchors = anchors + [dict(a) for a in CREATIVE_V4_EXTRA_ANCHORS]
        else:
            obj = {"over_refusal": [dict(x) for x in OVER_REFUSAL_PAIRS],
                   "ja_natural": [dict(x) for x in JA_NATURAL_PAIRS]}
    elif name in ("creative_v4", "over_refusal_v4"):
        obj = {"creative_v4": [dict(x) for x in CREATIVE_V4_PAIRS]}
        anchors = anchors + [dict(a) for a in CREATIVE_V4_EXTRA_ANCHORS]
    elif name == "custom":
        if not custom_pairs_path:
            raise ValueError("preset 'custom' requires a pairs .jsonl path")
        obj = {"custom": load_custom_pairs_jsonl(custom_pairs_path)}
    else:
        raise ValueError("unknown preset %r (expected one of %s or 'custom')" % (preset_name, ", ".join(PRESET_NAMES)))
    flat = [p for pairs in obj.values() for p in pairs]
    return {"preset": name, "objectives": obj, "pairs": flat, "anchors": anchors}
