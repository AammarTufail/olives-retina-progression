import pandas as pd

from retprog.columns import detect_columns, parse_path, suffix_key


def test_parse_olives_path():
    p = parse_path("/TREX DME/GILA/0201GOD/V1/OD/12.tif")
    assert p["trial"] == "TREX_DME"
    assert p["visit_kind"] == "V" and p["visit_num"] == 1
    assert p["laterality"] == "OD" and p["scan_idx"] == 12
    assert p["folder"] == "0201GOD"


def test_parse_week_and_windows_path():
    p = parse_path(r"PRIME\ARM1\0101OS\W24\OS\3.png")
    assert p["trial"] == "PRIME" and p["visit_kind"] == "W" and p["visit_num"] == 24
    assert p["laterality"] == "OS"


def test_detect_columns_and_override():
    df = pd.DataFrame(columns=["Path (Trial/Arm/Folder/Visit/Eye/Image Name)", "Scan (n/49)", "BCVA", "CST",
                               "Eye_ID", "Patient_ID"])
    m = detect_columns(df)
    assert m["path"].startswith("Path") and m["bcva"] == "BCVA" and m["patient"] == "Patient_ID"
    assert m["eye"] == "Eye_ID" and m["scan"].startswith("Scan")
    m2 = detect_columns(df, {"bcva_column": "CST"})
    assert m2["bcva"] == "CST"


def test_suffix_key_matches_zip_members():
    assert suffix_key("/TREX DME/GILA/0201GOD/V1/OD/12.tif") == suffix_key("OLIVES/TREX DME/GILA/0201GOD/V1/OD/12.tif")
