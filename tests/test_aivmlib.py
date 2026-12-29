import io
import json
import struct
from pathlib import Path
from typing import Any

import onnx
import pytest
from onnx import TensorProto, helper
from pydantic import ValidationError
from typer.testing import CliRunner

import aivmlib
from aivmlib.__main__ import app as cli_app
from aivmlib.schemas.aivm_manifest import ModelArchitecture, ModelFormat
from aivmlib.schemas.style_bert_vits2 import StyleBertVITS2HyperParameters


def _build_minimal_safetensors_bytes(tensor_values: tuple[float, ...] = (1.0, -2.5, 3.25)) -> tuple[bytes, bytes]:
    """
    テスト用の最小 Safetensors バイナリとテンソルデータのバイト列を生成する。

    Args:
        tensor_values (tuple[float, ...]): 格納する float32 値のタプル

    Returns:
        tuple[bytes, bytes]: (有効な Safetensors バイト列, テンソルデータのバイト列)
    """

    tensor_bytes = struct.pack(f'<{len(tensor_values)}f', *tensor_values)
    header = {
        'dummy': {
            'dtype': 'F32',
            'shape': [len(tensor_values)],
            'data_offsets': [0, len(tensor_bytes)],
        }
    }
    header_bytes = json.dumps(header, ensure_ascii=False).encode('utf-8')
    return struct.pack('<Q', len(header_bytes)) + header_bytes + tensor_bytes, tensor_bytes


def _extract_safetensors_tensor_body(safetensors_bytes: bytes) -> bytes:
    """
    Safetensors バイト列からヘッダ以降のテンソルデータのバイト列だけを取り出す。

    Args:
        safetensors_bytes (bytes): Safetensors バイト列

    Returns:
        bytes: ヘッダ直後から末尾までのテンソルデータのバイト列
    """

    header_size = struct.unpack('<Q', safetensors_bytes[:8])[0]
    return safetensors_bytes[8 + header_size :]


def _build_minimal_onnx_bytes(extra_props: dict[str, str] | None = None) -> bytes:
    """
    テスト用の最小 ONNX バイナリを生成する。

    Args:
        extra_props (dict[str, str] | None): 事前に埋め込む metadata_props

    Returns:
        bytes: 有効な ONNX Protobuf バイト列
    """

    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])
    node = helper.make_node('Identity', inputs=['x'], outputs=['y'])
    graph = helper.make_graph([node], 'minimal_graph', [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    if extra_props:
        for key, value in extra_props.items():
            entry = model.metadata_props.add()
            entry.key = key
            entry.value = value
    return model.SerializeToString()


def _sample_hyper_parameters_dict(
    extra_fields: bool = False,
    *,
    use_jp_extra: bool = True,
    spk2id: dict[str, int] | None = None,
    style2id: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    テスト用の Style-Bert-VITS2 ハイパーパラメータ辞書を返す。

    Args:
        extra_fields (bool): 各階層に未知の追加キーを含めるかどうか
        use_jp_extra (bool): JP-Extra フラグの値
        spk2id (dict[str, int] | None): 話者名と ID の対応表
        style2id (dict[str, int] | None): スタイル名と ID の対応表

    Returns:
        dict[str, Any]: ハイパーパラメータ辞書
    """

    speakers = spk2id if spk2id is not None else {'TestSpeaker': 0}
    styles = style2id if style2id is not None else {'Neutral': 0, 'Happy': 1}
    data: dict[str, Any] = {
        'model_name': 'TestSpeaker',
        'version': '2.7.0-JP-Extra' if use_jp_extra else '2.4.1',
        'train': {
            'batch_size': 2,
        },
        'data': {
            'use_jp_extra': use_jp_extra,
            'n_speakers': len(speakers),
            'spk2id': speakers,
            'num_styles': len(styles),
            'style2id': styles,
        },
        'model': {
            'gin_channels': 512,
            'use_cumulative_duration_rounding': True,
            'slm': {
                'sr': 16000,
            },
        },
    }
    if extra_fields:
        data['future_top_key'] = 'keep_top'
        data['train']['future_train_flag'] = True
        data['data']['future_data_key'] = 123
        data['model']['future_model_option'] = {'nested': [1, 2]}
        data['model']['slm']['future_slm_key'] = 'keep_slm'
    return data


def test_hyper_parameters_preserves_unknown_keys_and_validates_known_types() -> None:
    """
    全階層の未知キーが JSON 往復で保持され、既知フィールドの型違いは ValidationError になることを確認する。
    """

    payload = _sample_hyper_parameters_dict(extra_fields=True)
    parsed = StyleBertVITS2HyperParameters.model_validate_json(json.dumps(payload))
    dumped = json.loads(parsed.model_dump_json())

    assert dumped['future_top_key'] == 'keep_top'
    assert dumped['train']['future_train_flag'] is True
    assert dumped['data']['future_data_key'] == 123
    assert dumped['model']['use_cumulative_duration_rounding'] is True
    assert dumped['model']['future_model_option'] == {'nested': [1, 2]}
    assert dumped['model']['slm']['future_slm_key'] == 'keep_slm'

    with pytest.raises(ValidationError):
        StyleBertVITS2HyperParameters.model_validate({'model': {'gin_channels': 'not_an_int'}})


def test_aivm_roundtrip_preserves_metadata_and_unknown_hyper_parameters() -> None:
    """
    AIVM (Safetensors) への書き込みと読み込みの往復で、マニフェスト・スタイルベクトル・未知のハイパーパラメータが保持されることを確認する。
    """

    hp_bytes = json.dumps(_sample_hyper_parameters_dict(extra_fields=True)).encode('utf-8')
    style_vec_bytes = b'dummy-style-vectors-payload'

    metadata = aivmlib.generate_aivm_metadata(
        ModelArchitecture.StyleBertVITS2JPExtra,
        io.BytesIO(hp_bytes),
        io.BytesIO(style_vec_bytes),
    )
    assert metadata.manifest.name == 'TestSpeaker'
    assert metadata.manifest.speakers[0].supported_languages == ['ja']
    assert metadata.manifest.speakers[0].styles[0].name == 'ノーマル'
    assert metadata.manifest.speakers[0].styles[1].name == 'Happy'

    safetensors_bytes, expected_tensor_body = _build_minimal_safetensors_bytes()
    aivm_bytes = aivmlib.write_aivm_metadata(io.BytesIO(safetensors_bytes), metadata)
    restored = aivmlib.read_aivm_metadata(io.BytesIO(aivm_bytes))

    assert restored.manifest.model_format == ModelFormat.Safetensors
    assert restored.manifest.name == 'TestSpeaker'
    assert restored.style_vectors == style_vec_bytes
    assert _extract_safetensors_tensor_body(aivm_bytes) == expected_tensor_body
    dumped_hp = json.loads(restored.hyper_parameters.model_dump_json())
    assert dumped_hp['future_top_key'] == 'keep_top'
    assert dumped_hp['model']['use_cumulative_duration_rounding'] is True
    assert dumped_hp['model']['future_model_option'] == {'nested': [1, 2]}
    assert dumped_hp['model']['slm']['future_slm_key'] == 'keep_slm'


def test_aivmx_roundtrip_preserves_onnx_graph_and_unknown_hyper_parameters() -> None:
    """
    AIVMX (ONNX) への書き込みと読み込みの往復で、ONNX グラフと未知のハイパーパラメータが保持されることを確認する。
    """

    hp_bytes = json.dumps(_sample_hyper_parameters_dict(extra_fields=True)).encode('utf-8')
    style_vec_bytes = b'dummy-style-vectors-payload'

    metadata = aivmlib.generate_aivm_metadata(
        ModelArchitecture.StyleBertVITS2JPExtra,
        io.BytesIO(hp_bytes),
        io.BytesIO(style_vec_bytes),
    )

    aivmx_bytes = aivmlib.write_aivmx_metadata(io.BytesIO(_build_minimal_onnx_bytes()), metadata)
    restored = aivmlib.read_aivmx_metadata(io.BytesIO(aivmx_bytes))

    assert restored.manifest.model_format == ModelFormat.ONNX
    assert restored.style_vectors == style_vec_bytes
    dumped_hp = json.loads(restored.hyper_parameters.model_dump_json())
    assert dumped_hp['model']['use_cumulative_duration_rounding'] is True
    assert dumped_hp['model']['future_model_option'] == {'nested': [1, 2]}

    onnx_model = onnx.load_from_string(aivmx_bytes)
    assert [node.op_type for node in onnx_model.graph.node] == ['Identity']


def test_non_jp_extra_generates_multilingual_languages_and_keeps_existing_normal_name() -> None:
    """
    非 JP-Extra モデルでは3言語（日本語・英語・中国語）が設定され、すでに「ノーマル」がある場合は Neutral を変換しないことを確認する。
    """

    hp = _sample_hyper_parameters_dict(
        use_jp_extra=False,
        style2id={'Neutral': 0, 'ノーマル': 1},
    )
    metadata = aivmlib.generate_aivm_metadata(
        ModelArchitecture.StyleBertVITS2,
        io.BytesIO(json.dumps(hp).encode('utf-8')),
        io.BytesIO(b'v1'),
    )

    assert metadata.manifest.model_architecture == ModelArchitecture.StyleBertVITS2
    assert metadata.manifest.speakers[0].supported_languages == ['ja', 'en-US', 'zh-CN']
    assert [style.name for style in metadata.manifest.speakers[0].styles] == ['Neutral', 'ノーマル']


def test_apply_aivm_manifest_to_hyper_parameters_syncs_multi_speaker_and_styles() -> None:
    """
    マニフェスト側でモデル名・複数話者名・スタイル名を書き換えたとき、ハイパーパラメータの ID 対応へ正しく反映されることを確認する。
    """

    hp = _sample_hyper_parameters_dict(
        spk2id={'SpeakerA': 0, 'SpeakerB': 2},
        style2id={'Neutral': 0, 'Calm': 3},
    )
    metadata = aivmlib.generate_aivm_metadata(
        ModelArchitecture.StyleBertVITS2JPExtra,
        io.BytesIO(json.dumps(hp).encode('utf-8')),
        io.BytesIO(b'v1'),
    )

    metadata.manifest.name = 'RenamedModel'
    metadata.manifest.speakers[0].name = '話者A改'
    metadata.manifest.speakers[1].name = '話者B改'
    for speaker in metadata.manifest.speakers:
        speaker.styles[0].name = '通常'
        speaker.styles[1].name = '落ち着き'

    aivmlib.apply_aivm_manifest_to_hyper_parameters(metadata)

    assert metadata.hyper_parameters.model_name == 'RenamedModel'
    assert metadata.hyper_parameters.data.n_speakers == 2
    assert metadata.hyper_parameters.data.spk2id == {'話者A改': 0, '話者B改': 2}
    assert metadata.hyper_parameters.data.num_styles == 2
    assert metadata.hyper_parameters.data.style2id == {'通常': 0, '落ち着き': 3}


def test_update_aivm_metadata_syncs_speakers_styles_and_languages() -> None:
    """
    update_aivm_metadata() で話者・スタイルの追加削除と対応言語変更が反映され、既存話者の UUID と名前が維持されることを確認する。
    """

    initial_hp = _sample_hyper_parameters_dict(
        use_jp_extra=True,
        spk2id={'SpeakerA': 0, 'SpeakerB': 1},
        style2id={'Neutral': 0, 'Happy': 1},
    )
    initial_meta = aivmlib.generate_aivm_metadata(
        ModelArchitecture.StyleBertVITS2JPExtra,
        io.BytesIO(json.dumps(initial_hp).encode('utf-8')),
        io.BytesIO(b'v1'),
    )
    initial_meta.manifest.speakers[0].name = 'カスタム話者A'
    original_speaker_a_uuid = initial_meta.manifest.speakers[0].uuid

    # SpeakerB を削除し SpeakerC を追加、スタイルは Happy を削除し Calm を追加、use_jp_extra を False へ変更
    updated_hp = _sample_hyper_parameters_dict(
        use_jp_extra=False,
        spk2id={'SpeakerA': 0, 'SpeakerC': 2},
        style2id={'Neutral': 0, 'Calm': 2},
    )
    updated_meta, warnings = aivmlib.update_aivm_metadata(
        initial_meta,
        io.BytesIO(json.dumps(updated_hp).encode('utf-8')),
        io.BytesIO(b'v2'),
    )

    assert [speaker.local_id for speaker in updated_meta.manifest.speakers] == [0, 2]
    assert updated_meta.manifest.speakers[0].uuid == original_speaker_a_uuid
    assert updated_meta.manifest.speakers[0].name == 'カスタム話者A'
    assert updated_meta.manifest.speakers[0].supported_languages == ['ja', 'en-US', 'zh-CN']
    assert [style.local_id for style in updated_meta.manifest.speakers[0].styles] == [0, 2]
    assert updated_meta.manifest.speakers[1].name == 'SpeakerC'
    assert updated_meta.style_vectors == b'v2'
    assert len(warnings) >= 3


def test_repeated_overwrites_preserve_tensor_bytes_and_avoid_duplicate_onnx_props() -> None:
    """
    AIVM / AIVMX へ2回連続でメタデータを上書きしても、テンソルデータが変化せず ONNX メタデータキーも重複しないことを確認する。
    """

    hp_bytes = json.dumps(_sample_hyper_parameters_dict(extra_fields=True)).encode('utf-8')
    metadata = aivmlib.generate_aivm_metadata(
        ModelArchitecture.StyleBertVITS2JPExtra,
        io.BytesIO(hp_bytes),
        io.BytesIO(b'v1'),
    )

    # AIVM を 2 回連続で上書き
    safetensors_bytes, expected_tensor_body = _build_minimal_safetensors_bytes()
    first_aivm = aivmlib.write_aivm_metadata(io.BytesIO(safetensors_bytes), metadata)
    metadata.manifest.name = 'SecondWrite'
    second_aivm = aivmlib.write_aivm_metadata(io.BytesIO(first_aivm), metadata)

    assert _extract_safetensors_tensor_body(second_aivm) == expected_tensor_body
    restored_aivm = aivmlib.read_aivm_metadata(io.BytesIO(second_aivm))
    assert restored_aivm.manifest.name == 'SecondWrite'

    # 既存カスタム metadata_props を持つ ONNX を 2 回連続で上書き
    base_onnx = _build_minimal_onnx_bytes(extra_props={'custom_key': 'custom_value'})
    first_aivmx = aivmlib.write_aivmx_metadata(io.BytesIO(base_onnx), metadata)
    metadata.manifest.name = 'ThirdWrite'
    second_aivmx = aivmlib.write_aivmx_metadata(io.BytesIO(first_aivmx), metadata)

    onnx_model = onnx.load_from_string(second_aivmx)
    keys = [prop.key for prop in onnx_model.metadata_props]
    assert len(keys) == len(set(keys))
    props_map = {prop.key: prop.value for prop in onnx_model.metadata_props}
    assert props_map['custom_key'] == 'custom_value'
    restored_aivmx = aivmlib.read_aivmx_metadata(io.BytesIO(second_aivmx))
    assert restored_aivmx.manifest.name == 'ThirdWrite'


@pytest.mark.parametrize(
    ('spk2id', 'style2id'),
    [
        ({}, {'Neutral': 0}),
        ({'SpeakerA': 0}, {}),
        ({'SpeakerA': 0, 'SpeakerB': 0}, {'Neutral': 0}),
        ({'SpeakerA': 0}, {'Neutral': 0, 'Happy': 0}),
        ({'SpeakerA': -1}, {'Neutral': 0}),
        ({'SpeakerA': 0}, {'Neutral': -1}),
        ({'SpeakerA': 0}, {'Neutral': 32}),
    ],
)
def test_generate_rejects_invalid_speaker_and_style_id_boundaries(
    spk2id: dict[str, int],
    style2id: dict[str, int],
) -> None:
    """
    空・重複・負数・上限超過 (32 以上) の話者 ID やスタイル ID を拒否することを確認する。
    """

    hp = _sample_hyper_parameters_dict(spk2id=spk2id, style2id=style2id)
    with pytest.raises(aivmlib.AivmValidationError):
        aivmlib.generate_aivm_metadata(
            ModelArchitecture.StyleBertVITS2JPExtra,
            io.BytesIO(json.dumps(hp).encode('utf-8')),
            io.BytesIO(b'v1'),
        )


def test_generate_rejects_missing_style_vectors_and_invalid_binary() -> None:
    """
    スタイルベクトル未指定や不正なバイナリ入力に対して AivmValidationError が送出されることを確認する。
    """

    hp = json.dumps(_sample_hyper_parameters_dict()).encode('utf-8')
    with pytest.raises(aivmlib.AivmValidationError):
        aivmlib.generate_aivm_metadata(
            ModelArchitecture.StyleBertVITS2JPExtra,
            io.BytesIO(hp),
            None,
        )

    with pytest.raises(aivmlib.AivmValidationError):
        aivmlib.read_aivm_metadata(io.BytesIO(b'not-a-safetensors-file'))

    with pytest.raises(aivmlib.AivmValidationError):
        aivmlib.read_aivmx_metadata(io.BytesIO(b'not-an-onnx-file'))


def test_validate_aivm_metadata_rejects_missing_keys_and_corrupted_payloads() -> None:
    """
    validate_aivm_metadata() が必須キー欠損・不正な JSON・不正な Base64 文字列を拒否することを確認する。
    """

    hp_bytes = json.dumps(_sample_hyper_parameters_dict()).encode('utf-8')
    valid_meta = aivmlib.generate_aivm_metadata(
        ModelArchitecture.StyleBertVITS2JPExtra,
        io.BytesIO(hp_bytes),
        io.BytesIO(b'v1'),
    )
    raw = aivmlib.serialize_aivm_metadata(valid_meta)

    for required_key in ('aivm_manifest', 'aivm_hyper_parameters'):
        broken = {k: v for k, v in raw.items() if k != required_key}
        with pytest.raises(aivmlib.AivmValidationError):
            aivmlib.validate_aivm_metadata(broken)

    without_style_vectors = {k: v for k, v in raw.items() if k != 'aivm_style_vectors'}
    assert aivmlib.validate_aivm_metadata(without_style_vectors).style_vectors is None

    with pytest.raises(aivmlib.AivmValidationError):
        aivmlib.validate_aivm_metadata({**raw, 'aivm_manifest': '{broken-json'})

    with pytest.raises(aivmlib.AivmValidationError):
        aivmlib.validate_aivm_metadata({**raw, 'aivm_style_vectors': '!!!not-valid-base64!!!'})


def test_cli_create_and_show_metadata_end_to_end(tmp_path: Path) -> None:
    """
    CLI の create-aivm・create-aivmx・show-metadata が一連のファイル生成と表示まで完走することを確認する。
    """

    runner = CliRunner()
    safetensors_bytes, _ = _build_minimal_safetensors_bytes()
    safetensors_path = tmp_path / 'model.safetensors'
    onnx_path = tmp_path / 'model.onnx'
    config_path = tmp_path / 'config.json'
    style_vec_path = tmp_path / 'style_vectors.npy'
    aivm_out = tmp_path / 'out.aivm'
    aivmx_out = tmp_path / 'out.aivmx'

    safetensors_path.write_bytes(safetensors_bytes)
    onnx_path.write_bytes(_build_minimal_onnx_bytes())
    config_path.write_text(json.dumps(_sample_hyper_parameters_dict(extra_fields=True)), encoding='utf-8')
    style_vec_path.write_bytes(b'cli-style-vectors')

    res_aivm = runner.invoke(
        cli_app,
        [
            'create-aivm',
            '-o',
            str(aivm_out),
            '-m',
            str(safetensors_path),
            '-h',
            str(config_path),
            '-s',
            str(style_vec_path),
        ],
    )
    assert res_aivm.exit_code == 0, res_aivm.output
    assert aivm_out.is_file()

    res_aivmx = runner.invoke(
        cli_app,
        [
            'create-aivmx',
            '-o',
            str(aivmx_out),
            '-m',
            str(onnx_path),
            '-h',
            str(config_path),
            '-s',
            str(style_vec_path),
        ],
    )
    assert res_aivmx.exit_code == 0, res_aivmx.output
    assert aivmx_out.is_file()

    res_show_aivm = runner.invoke(cli_app, ['show-metadata', str(aivm_out)])
    assert res_show_aivm.exit_code == 0, res_show_aivm.output
    assert 'TestSpeaker' in res_show_aivm.output

    res_show_aivmx = runner.invoke(cli_app, ['show-metadata', str(aivmx_out)])
    assert res_show_aivmx.exit_code == 0, res_show_aivmx.output
    assert 'TestSpeaker' in res_show_aivmx.output
