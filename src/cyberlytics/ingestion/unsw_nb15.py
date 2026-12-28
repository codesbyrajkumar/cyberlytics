
EXPECTED_COLUMNS = (
    "id",
    "dur",
    "proto",
    "service",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
    "attack_cat",
    "label",
)

TARGET_COLUMNS = (
    "label",
    "attack_cat",
)

IDENTIFIER_COLUMNS = ("id",)

CATEGORICAL_FEATURES = (
    "proto",
    "service",
    "state",
)

FEATURE_COLUMNS = tuple(
    column
    for column in EXPECTED_COLUMNS
    if column not in TARGET_COLUMNS
    and column not in IDENTIFIER_COLUMNS
)

NUMERICAL_FEATURES = tuple(
    column
    for column in FEATURE_COLUMNS
    if column not in CATEGORICAL_FEATURES
)

ATTACK_CATEGORIES = (
    "Normal",
    "Analysis",
    "Backdoor",
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic",
    "Reconnaissance",
    "Shellcode",
    "Worms",
)


def validate_columns(columns):

    columns = list(columns)

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate columns detected")

    missing = set(EXPECTED_COLUMNS) - set(columns)
    unexpected = set(columns) - set(EXPECTED_COLUMNS)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unexpected columns: {sorted(unexpected)}"
        )
