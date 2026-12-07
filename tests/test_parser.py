"""Unit tests for the universal parser agent."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agents.parser_agent import (
    detect_format,
    iter_parse_logs,
    load_canonical_parquet,
    parse_logs,
    save_canonical_parquet,
)
from core.schema import CANONICAL_COLUMNS, CANONICAL_PANDAS_DTYPES, CanonicalLogEvent


def _assert_canonical_df(df: pd.DataFrame) -> None:
    assert list(df.columns) == list(CANONICAL_COLUMNS)
    for col, expected_dtype in CANONICAL_PANDAS_DTYPES.items():
        if expected_dtype != "object":
            assert str(df[col].dtype) == expected_dtype, (col, df[col].dtype, expected_dtype)


def test_parse_openstack_sample_fields(tmp_path: Path) -> None:
    log_file = tmp_path / "OpenStack_sample.log"
    log_file.write_text(
        "\n".join(
            [
                'nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-38101a0b] 10.11.10.1 "GET /v2/servers HTTP/1.1" status: 200 len: 1893 time: 0.250',
                "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:20.345 2931 WARNING nova.virt.libvirt.imagecache [req-addc1839 - -] Unknown base file: /var/lib/nova/instances",
            ]
        ),
        encoding="utf-8",
    )

    fmt, _ = detect_format(log_file)
    assert fmt == "openstack"

    df = parse_logs(log_file, dataset_id="OpenStack")
    _assert_canonical_df(df)
    assert len(df) == 2
    assert df.loc[0, "service"] == "nova-api"
    assert df.loc[0, "level"] == "INFO"
    assert int(df.loc[0, "http_status"]) == 200
    assert abs(float(df.loc[0, "latency"]) - 250.0) < 1e-6
    assert df.loc[1, "level"] == "WARN"
    assert pd.isna(df.loc[1, "http_status"])
    assert pd.isna(df.loc[1, "latency"])
    assert df["label"].isna().all()


def test_parse_bgl_hdfs_apache_linux_formats(tmp_path: Path) -> None:
    bgl = tmp_path / "BGL.log"
    bgl.write_text(
        "\n".join(
            [
                "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
                "APPREAD 1117869872 2005.06.04 R04-M1-N4-I:J18-U11 2005-06-04-00.24.32.432192 R04-M1-N4-I:J18-U11 RAS APP FATAL ciod: failed to read message",
            ]
        ),
        encoding="utf-8",
    )
    df_bgl = parse_logs(bgl, dataset_id="BGL")
    _assert_canonical_df(df_bgl)
    assert list(df_bgl["label"]) == [0, 1]
    assert df_bgl.loc[1, "level"] == "FATAL"
    assert df_bgl.loc[0, "host"] == "R02-M1-N0-C:J12-U11"

    hdfs = tmp_path / "HDFS.log"
    hdfs.write_text(
        "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating\n",
        encoding="utf-8",
    )
    df_hdfs = parse_logs(hdfs, dataset_id="HDFS")
    _assert_canonical_df(df_hdfs)
    assert df_hdfs.loc[0, "service"] == "dfs.DataNode"
    assert df_hdfs.loc[0, "level"] == "INFO"

    apache = tmp_path / "Apache.log"
    apache.write_text(
        "[Sun Dec 04 04:47:44 2005] [error] mod_jk child workerEnv in error state 6\n",
        encoding="utf-8",
    )
    df_apache = parse_logs(apache, dataset_id="Apache")
    _assert_canonical_df(df_apache)
    assert df_apache.loc[0, "level"] == "ERROR"
    assert df_apache.loc[0, "timestamp"].year == 2005

    linux = tmp_path / "Linux.log"
    linux.write_text(
        "\n".join(
            [
                "Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; rhost=218.188.2.4",
                "Jul  9 12:16:52 combo ftpd[23156]: connection from 211.167.68.59 () at Sat Jul  9 12:16:52 2005",
            ]
        ),
        encoding="utf-8",
    )
    df_linux_auto = parse_logs(linux, dataset_id="Linux")
    _assert_canonical_df(df_linux_auto)
    # Year inferred from embedded ctime timestamp (2005) and flagged in attributes
    assert df_linux_auto.loc[0, "timestamp"].year == 2005
    assert df_linux_auto.loc[0, "attributes"]["year_inferred"] is True
    assert df_linux_auto.loc[0, "attributes"]["raw_timestamp"] == "Jun 14 15:16:01"

    df_linux_strict = parse_logs(linux, dataset_id="Linux", infer_missing_year=False)
    assert pd.isna(df_linux_strict.loc[0, "timestamp"])

    df_linux_year = parse_logs(linux, dataset_id="Linux", default_year=2006)
    assert df_linux_year.loc[0, "timestamp"].year == 2006

    # Yearless log without embedded year defaults to 2005
    openssh = tmp_path / "OpenSSH.log"
    openssh.write_text(
        "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186\n",
        encoding="utf-8",
    )
    df_ssh = parse_logs(openssh, dataset_id="OpenSSH")
    assert df_ssh.loc[0, "timestamp"].year == 2005
    assert df_ssh.loc[0, "attributes"]["year_inferred"] is True


def test_parse_generic_json_and_chunked_streaming(tmp_path: Path) -> None:
    unknown = tmp_path / "custom.log"
    unknown.write_text(
        "\n".join(
            [
                "2026-01-10T10:00:00Z ERROR payment checkout failed status=502 latency=120ms",
                "unstructured line without timestamp or severity",
            ]
        ),
        encoding="utf-8",
    )
    fmt, _ = detect_format(unknown)
    assert fmt == "generic"
    df_gen = parse_logs(unknown, dataset_id="CustomApp")
    _assert_canonical_df(df_gen)
    assert df_gen.loc[0, "level"] == "ERROR"
    assert int(df_gen.loc[0, "http_status"]) == 502
    assert float(df_gen.loc[0, "latency"]) == 120.0
    assert pd.isna(df_gen.loc[1, "timestamp"])
    assert pd.isna(df_gen.loc[1, "level"])

    json_file = tmp_path / "events.json"
    json_file.write_text(
        json.dumps(
            [
                {
                    "timestamp": "2026-01-10T10:00:00Z",
                    "service": "auth",
                    "level": "WARN",
                    "raw_msg": "Token nearing expiry",
                }
            ]
        ),
        encoding="utf-8",
    )
    df_json = parse_logs(json_file, dataset_id="Sample")
    _assert_canonical_df(df_json)
    assert df_json.loc[0, "service"] == "auth"

    # Verify chunked streaming yields identical schema and row count
    chunks = list(iter_parse_logs(unknown, dataset_id="CustomApp", chunk_size=1))
    assert len(chunks) == 2
    for chunk in chunks:
        _assert_canonical_df(chunk)

    # Validate row conversion against Pydantic CanonicalLogEvent
    row_dict = df_gen.iloc[0].to_dict()
    row_dict["http_status"] = int(row_dict["http_status"])
    row_dict["label"] = None
    CanonicalLogEvent(**row_dict)

    # Validate Parquet round-trip even when attributes dicts are empty
    parquet_path = tmp_path / "canonical.parquet"
    save_canonical_parquet(df_gen, parquet_path)
    loaded = load_canonical_parquet(parquet_path)
    _assert_canonical_df(loaded)
    assert loaded.loc[0, "attributes"] == {}


def test_structured_csv_edge_cases_and_empty_inputs(tmp_path: Path) -> None:
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    df_empty = parse_logs(empty_json, dataset_id="Empty")
    _assert_canonical_df(df_empty)
    assert len(df_empty) == 0

    empty_pq = tmp_path / "empty.parquet"
    save_canonical_parquet(df_empty, empty_pq)
    loaded_empty = load_canonical_parquet(empty_pq)
    _assert_canonical_df(loaded_empty)
    assert len(loaded_empty) == 0

    csv_file = tmp_path / "mixed.csv"
    csv_file.write_text(
        "\n".join(
            [
                "LineId,Date,Time,Logrecord,Level,Component,Content,http_status,latency,host",
                '1,2017-05-16,00:00:00.008,nova-api.log.1,INFO,nova.wsgi,"GET /v2",999,150ms,',
                '2,2017-05-16,00:00:01.000,,WARN,nova.compute,"Disk slow",503,-5,',
            ]
        ),
        encoding="utf-8",
    )
    df_csv = parse_logs(csv_file, dataset_id="OpenStack")
    _assert_canonical_df(df_csv)
    assert df_csv.loc[0, "service"] == "nova-api"
    assert pd.isna(df_csv.loc[0, "http_status"])  # 999 out of 100..599 range rejected
    assert float(df_csv.loc[0, "latency"]) == 150.0
    assert pd.isna(df_csv.loc[0, "host"])  # empty string becomes NA, not ""
    assert int(df_csv.loc[1, "http_status"]) == 503
    assert pd.isna(df_csv.loc[1, "latency"])  # negative latency rejected


def test_drain3_masking_and_chunk_consistency(tmp_path: Path) -> None:
    sample = tmp_path / "hdfs_multi.log"
    sample.write_text(
        "\n".join(
            [
                "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating",
                "081109 203807 222 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-6952295868487656571 terminating",
                "081109 204005 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.73.220:50010 is added to blk_7128370237687728475 size 67108864",
            ]
        ),
        encoding="utf-8",
    )
    df_full = parse_logs(sample, dataset_id="HDFS", chunk_size=100)
    df_chunked = parse_logs(sample, dataset_id="HDFS", chunk_size=1)
    assert list(df_full["template_id"]) == list(df_chunked["template_id"])
    assert df_full.loc[0, "template_id"] == df_full.loc[1, "template_id"]
    assert "<BLK>" in df_full.loc[0, "template"]
    assert "<IP>" in df_full.loc[2, "template"]
