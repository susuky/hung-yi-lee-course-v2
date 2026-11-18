# 第123批交接

兩片2019錄影已完整讀完，分別補入既有消去法與RREF章。

## 本批增補

- 消去法：兩式同留x5時的相等限制，接回可選參數組。
- 2張影片原幀、1張官方原頁；所有採用圖皆已原尺寸閱讀。
- 兩章各加2019課表對應列，六個原連結完整保留。
- 原章全部136節、120題與兩份Notebook保留。

## 來源閱讀

- 69頁PDF、69張PPT、25份備註、兩片共311段ASR。
- 1605張候選幀與54張接觸表全看；兩章目前已有的2016與2021圖解逐段比較。
- 2019公開課表沒有當堂口頭提到的HW1／Python助教教材連結。

## 合稿方式

additions.json的lessons[]各自提供candidate、fresh_baseline、patches及sources_added；top-level另有依lesson_id分組所需的完整patches和sources_by_lesson。正式shared檔由root接。

### solving-linear-equations-2016

- 基線：66節／84圖／60題。
- 候選：66節／85圖／60題。
- 候選：sources/notes/20261118-hundredtwentythird-la-solving-rref2019-solving-linear-equations-2016-candidate.json
- 對照：sources/notes/20261118-hundredtwentythird-la-solving-rref2019-solving-linear-equations-2016-fresh-baseline.json

### rref-structure-2016

- 基線：70節／80圖／60題。
- 候選：70節／82圖／60題。
- 候選：sources/notes/20261118-hundredtwentythird-la-solving-rref2019-rref-structure-2016-candidate.json
- 對照：sources/notes/20261118-hundredtwentythird-la-solving-rref2019-rref-structure-2016-fresh-baseline.json

## 實際驗算

9項精確計算通過。原系統殘差、兩式右側相等與參數轉換均已執行。

## 實際作業紀錄

{
  "fresh_claim": {
    "job": "f16bfb79a29343369f95acb8f145db0b",
    "exit_code": 0
  },
  "materials": {
    "process": "09f58f0a98fb45498d72ab0ab3082f2d",
    "observation": "29fe30d2434249e9b69584b213a4fca1",
    "exit_code": 0
  },
  "source_pipeline": {
    "process": "899d64269e98435aa86d97a07e539ee6",
    "observation": "dc14463eed1c42cf8f70e92aa4f759c2",
    "exit_code": 0,
    "cursor": 7651
  },
  "full_asr_reading": {
    "JER": [
      "703b29418f164b0189a3cf9f074d2fc2",
      "577a3f232bb344b488a1846a5d3c5c86",
      "665f5a1197d2498087fcecb0784957f4",
      "8e06d396c9a74322bb14f2a176dfdf99",
      "d6a9417b27b8428ca55229b922197c41"
    ],
    "Om9": [
      "8899e5017ecc49648efe04df4bc202d3",
      "b1a76d537563454f8d8c08983525a59a",
      "64a9c0e6bb7e4fcc9a1cfe29addd0c45",
      "031cc9a28a4f47bd9a55028b9f087843",
      "028865f4034c41eb871fd5e886ff49c1",
      "3d0a37f76a894cceb3335cfbe154300b",
      "9905ab14f0b341e3949cd0af0f9db689",
      "284d8c9ecad94966a0b9b8c210d0eaa8"
    ],
    "cues": 311
  },
  "author_numeric": {
    "process": "8f3eb1b7307c4f84a6d54c4e2f1f4346",
    "observation": "686f3098453c429eb7b7914d1fbb9d24",
    "exit_code": 0,
    "packets": 2,
    "checks": 9
  },
  "reading_complete": {
    "job": "7c34255634d84fe5b5a456df50219965",
    "exit_code": 0
  },
  "author_build": {
    "job": "6ee4b216df0940f6a3cb6fc1aa7cd7b3",
    "exit_code": 0
  },
  "author_qa": {
    "job": "8f8699d9c5034770ad0db5c94020651f",
    "exit_code": 0
  },
  "initial_author_count_fix": {
    "initial_job": "7e47029dc42c4434824c5310937099d3",
    "initial_exit_code": 1,
    "fix_job": "3a488e61d7144ed980260ddbfbd144e3",
    "reason": "RREF舊36詳解的id為worked-practice-*，作者count已改為計全部details；正式檔未修改。"
  },
  "selected_native": {
    "JER3378": "c8a795c16b0f41dc8eb9a163d325cf1d",
    "Om5286": "049053a2bca74820be1e9f63c0d65766",
    "PDF22": "95871ec4bf8346708d34385df254e4ff"
  },
  "asr_notation_evidence": {
    "job": "c156a138018e455ca725b746d235fc54",
    "exit_code": 0
  }
}
