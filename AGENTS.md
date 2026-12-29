# AGENTS.md

Aivis Voice Model ファイル (`.aivm` / `.aivmx`) のメタデータ生成・検証・読み書きを行う Python ライブラリおよび CLI (`aivmlib`)。

## 開発環境とコマンド

パッケージマネージャは **uv** を使用する (pip・poetry は使わない)。

```bash
uv sync --group dev   # 開発依存関係のインストール
uv run task lint      # ruff check --fix . ; pyright
uv run task format    # ruff format .
uv run task typecheck # pyright
uv run task test      # pytest
```

## コーディングルール

- Python 3.10 以上を対象とし、組み込みの型注釈 (`list[str]` / `dict[str, Any]` / `X | None`) を使用する
- フォーマッタは Ruff を使用し、文字列リテラルは**シングルクオート**、最大行長は 120 文字とする
- Pyright は `strict` モードで運用し、診断設定の正本は `pyproject.toml` の `[tool.pyright]` に置く (`.vscode/settings.json` へ重複定義しない)
- コメントと Docstring は日本語で記述する (Google Style Docstring)
- コードを変更したら `uv run task format`・`uv run task lint`・`uv run task test` を実行してエラーがないことを確認する

## プロジェクト構造

```text
aivmlib/
  __init__.py               # 公開 API (generate / update / validate / read / write / serialize / apply)
  __main__.py               # CLI エントリーポイント (`aivmlib`)
  utils.py                  # 補助ユーティリティ
  schemas/
    aivm_manifest.py        # AIVM マニフェスト・メタデータの Pydantic スキーマ定義
    aivm_manifest_constants.py # デフォルトアイコン等の定数
    style_bert_vits2.py     # Style-Bert-VITS2 ハイパーパラメータの Pydantic スキーマ定義
tests/                      # pytest テスト
```

## 設計上の重要な前提

- `StyleBertVITS2HyperParameters` および配下のモデル群は `extra='allow'` を設定している。既知フィールドの型検証は維持しつつ、学習フレームワーク側で追加された未知のハイパーパラメータは切り捨てずにそのまま保持して書き戻す
- `aivmlib-web` (TypeScript 版) とスキーマ・バリデーション仕様を揃えること。スキーマやメタデータ仕様を変更する際は、両リポジトリの整合性を確認する
- このリポジトリは公開 OSS である。コード・コメント・テスト・コミットメッセージに非公開リポジトリの情報や実モデル固有の固有名詞を含めず、テストには最小の合成データを使用する
