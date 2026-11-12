from __future__ import annotations
import warnings

import pytest

from brand_study import config
from brand_study.config import ConfigError
from brand_study.queries import load_queries

HEADER = "id,sector,query,query_type,city,notes\n"


def write(tmp_path, body):
    p = tmp_path / "q.csv"
    p.write_text(HEADER + body)
    return p


def test_shipped_query_file_is_valid():
    qs = load_queries(config.DEFAULT_QUERIES)
    assert len(qs) == 50
    assert sum(q.sector == "coffee" for q in qs) == 25
    assert {q.city for q in qs if q.query_type == "local"} <= set(config.CITY_LOCATIONS)
    assert all(q.location == config.STATE_LOCATION for q in qs if q.query_type == "broad")


def test_duplicate_id(tmp_path):
    p = write(tmp_path, "a_1,coffee,x,broad,,\na_1,coffee,y,broad,,\n")
    with pytest.raises(ConfigError, match="line 3: duplicate id"):
        load_queries(p, warn=False)


def test_local_without_city(tmp_path):
    with pytest.raises(ConfigError, match="needs a city"):
        load_queries(write(tmp_path, "a_1,coffee,coffee in Tampa,local,,\n"), warn=False)


def test_unknown_city(tmp_path):
    with pytest.raises(ConfigError, match="not in CITY_LOCATIONS"):
        load_queries(write(tmp_path, "a_1,coffee,coffee in Naples,local,Naples,\n"), warn=False)


def test_broad_with_city_rejected(tmp_path):
    with pytest.raises(ConfigError, match="empty city"):
        load_queries(write(tmp_path, "a_1,coffee,coffee,broad,Tampa,\n"), warn=False)


def test_local_text_without_city_only_warns(tmp_path):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        qs = load_queries(write(tmp_path, "a_1,coffee,best latte art,local,Tampa,\n"))
    assert len(qs) == 1
    assert any("names neither" in str(x.message) for x in w)


def test_same_text_different_location_ok_same_location_rejected(tmp_path):
    ok = write(tmp_path, "a_1,coffee,coffee shop near me,local,Tampa,\na_2,coffee,coffee shop near me,local,Miami,\n")
    assert len(load_queries(ok, warn=False)) == 2
    bad = write(tmp_path, "a_1,coffee,coffee shop near me,local,Tampa,\na_2,coffee,Coffee shop near me,local,Tampa,\n")
    with pytest.raises(ConfigError, match="same query text and location"):
        load_queries(bad, warn=False)


def test_invalid_sector_and_type(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_queries(write(tmp_path, "a_1,tea,x,broad,,\na_2,coffee,y,national,,\n"), warn=False)
    assert "line 2: invalid sector" in str(e.value) and "line 3: invalid query_type" in str(e.value)


# --- Query set v2: wording types and pairs ------------------------------------------------

from collections import Counter  # noqa: E402
import csv  # noqa: E402

from brand_study.queries import (_city_mentioned, pair_adjacent_order, query_set_digest,  # noqa: E402
                                 resolve_query_path)

HEADER2 = "id,sector,query,query_type,city,notes,wording_type,pair_id\n"
BASE2 = ("c_l_01,coffee,best coffee shop in Tampa,local,Tampa,,best,\n"
         "c_b_01,coffee,best decaf coffee beans,broad,,,best,\n"
         "c_b_02,coffee,where to buy coffee beans online,broad,,,other,\n")


def write2(tmp_path, body):
    p = tmp_path / "q2.csv"
    p.write_text(HEADER2 + BASE2 + body)
    return p


def test_v2_file_loads_clean():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        qs = load_queries("v2")
    assert [str(x.message) for x in w] == []
    assert len(qs) == 100 and len({x.id for x in qs}) == 100
    assert Counter(x.sector for x in qs) == {"coffee": 49, "skincare": 51}
    assert Counter(x.wording_type for x in qs) == {"best": 38, "natural_question": 38, "price": 4,
                                                   "specific_need": 6, "advice": 4, "other": 10}
    assert sum(1 for x in qs if x.pair_id) == 38
    pairs = Counter(f"{x.sector}/{x.query_type}" for x in qs if x.pair_id)
    assert pairs == {"coffee/broad": 9, "coffee/local": 9, "skincare/broad": 13, "skincare/local": 7}


def test_v2_keeps_v1_rows_unchanged():
    cols = ["id", "sector", "query", "query_type", "city", "notes"]
    with config.DEFAULT_QUERIES.open(newline="", encoding="utf-8") as f:
        v1 = [[r[c] for c in cols] for r in csv.DictReader(f)]
    with config.QUERIES_V2.open(newline="", encoding="utf-8") as f:
        v2 = [[r[c] for c in cols] for r in csv.DictReader(f)]
    assert v2[:50] == v1
    # the first 50 data lines are byte-identical to v1 plus the two new columns
    v1_lines = config.DEFAULT_QUERIES.read_text(encoding="utf-8").splitlines()[1:]
    v2_lines = config.QUERIES_V2.read_text(encoding="utf-8").splitlines()[1:51]
    assert all(b.startswith(a + ",") for a, b in zip(v1_lines, v2_lines))


def test_every_best_query_paired_once_with_matching_topic_fields():
    qs = load_queries("v2", warn=False)
    by_id = {x.id: x for x in qs}
    best = {x.id for x in qs if x.wording_type == "best"}
    paired = Counter(x.pair_id for x in qs if x.pair_id)
    assert set(paired) == best and set(paired.values()) == {1}
    for x in qs:
        if x.wording_type == "natural_question":
            t = by_id[x.pair_id]
            assert (x.sector, x.city, x.query_type, x.location) == (t.sector, t.city, t.query_type, t.location)
            assert not x.query.lower().startswith("best") and x.query.endswith("?")
            assert "best" not in x.query.lower().split()
        if x.query_type == "local" and x.id not in {y.id for y in load_queries("v1", warn=False)}:
            assert _city_mentioned(x.query, x.city) and "near me" not in x.query.lower()


def test_new_queries_name_no_brand():
    from brand_study.entities import find_aliases
    from brand_study.labeling import Labeler, load_rules
    lab = Labeler(load_rules())
    v1_ids = {x.id for x in load_queries("v1", warn=False)}
    qs = load_queries("v2", warn=False)
    by_id = {x.id: x for x in qs}
    for x in qs:
        if x.id in v1_ids:
            continue
        hits = set(find_aliases([(x.query, "paragraph")], lab.alias_index_for(x.sector)))
        if x.pair_id:  # an alias already in the paired v1 query (none today) would not be new
            hits -= set(find_aliases([(by_id[x.pair_id].query, "paragraph")], lab.alias_index_for(x.sector)))
        assert not hits, (x.id, x.query, hits)


def test_v1_file_untagged_and_helpers():
    v1 = load_queries(config.DEFAULT_QUERIES, warn=False)
    assert all(x.wording_type == "" and x.pair_id == "" for x in v1)
    assert resolve_query_path("v2") == config.QUERIES_V2 and resolve_query_path("v1") == config.DEFAULT_QUERIES
    assert str(resolve_query_path("x/y.csv")) == "x/y.csv"
    v2 = load_queries("v2", warn=False)
    tagged_v1 = [x for x in v2 if x.id in {y.id for y in v1}]
    assert query_set_digest(tagged_v1) == query_set_digest(v1)  # tags and notes do not change the digest
    assert query_set_digest(v2) != query_set_digest(v1)
    order = [x.id for x in pair_adjacent_order(v2)]
    for x in v2:
        if x.pair_id:
            assert order.index(x.id) == order.index(x.pair_id) + 1
    assert len(order) == 100 and order[:2] == ["cof_b_01", "cof_b_nq01"]


@pytest.mark.parametrize("body, msg", [
    ("n_1,coffee,where can I get coffee in Tampa?,local,Tampa,,question,\n", "invalid wording_type"),
    ("n_1,coffee,where can I get coffee in Tampa?,local,Tampa,,natural_question,zz_99\n", "not a query id"),
    ("n_1,coffee,where should I buy beans online?,broad,,,natural_question,c_b_02\n", "not 'best'"),
    ("n_1,skincare,what decaf beans taste good?,broad,,,natural_question,c_b_01\n", "sector 'skincare' differs"),
    ("n_1,coffee,where can I get coffee in Miami?,local,Miami,,natural_question,c_l_01\n", "city 'Miami' differs"),
    ("n_1,coffee,where can I get coffee in Tampa?,broad,,,natural_question,c_l_01\n", "differs from its pair"),
    ("n_1,coffee,where can I get coffee in Tampa?,local,Tampa,,natural_question,c_l_01\n"
     "n_2,coffee,any good coffee shops in Tampa?,local,Tampa,,natural_question,c_l_01\n", "already paired with n_1"),
    ("n_1,coffee,cheap coffee in Tampa,local,Tampa,,price,c_l_01\n", "only allowed on natural_question"),
    ("n_1,coffee,where can I get coffee in Tampa?,local,Tampa,,natural_question,\n", "needs a pair_id"),
    ("n_1,coffee,best coffee near the beach in Tampa,local,Tampa,,natural_question,c_l_01\n",
     "starts with 'best'"),
    ("n_1,coffee,cheap coffee in Tampa,local,Tampa,,best,\n", "needs a text that starts with 'best '"),
    ("n_1,coffee,Where can I get coffee in Tampa,local,Tampa,,natural_question,c_l_01\n"
     "n_2,coffee,where can i get   coffee in tampa?,local,Tampa,,other,\n", "same query text and location"),
    ("n_1,coffee,where can I get coffee in Tampa?,local,Tampa,,natural_question,n_1\n", "cannot pair with itself"),
])
def test_v2_validation_errors(tmp_path, body, msg):
    with pytest.raises(ConfigError, match=msg):
        load_queries(write2(tmp_path, body), warn=False)


def test_v2_pair_may_point_forward_and_warns_on_style(tmp_path):
    p = tmp_path / "fwd.csv"
    p.write_text(HEADER2 + "n_1,coffee,the best spot for coffee in Tampa,local,Tampa,,natural_question,c_l_01\n"
                 + BASE2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        qs = load_queries(p)
    msgs = " ".join(str(x.message) for x in w)
    assert len(qs) == 4 and "contains the word 'best'" in msgs and "does not end with '?'" in msgs


def test_pair_id_without_wording_column_rejected(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("id,sector,query,query_type,city,notes,pair_id\na_1,coffee,x,broad,,,a_2\n")
    with pytest.raises(ConfigError, match="needs a wording_type column"):
        load_queries(p, warn=False)


def test_sector_balance_warning_is_relative(tmp_path):
    rows = "".join(f"c_{i},coffee,coffee query {i},broad,,\n" for i in range(12)) + \
        "".join(f"s_{i},skincare,skincare query {i},broad,,\n" for i in range(12))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        load_queries(write(tmp_path, rows))
    assert not [x for x in w if "sector" in str(x.message)]
    rows = "".join(f"c_{i},coffee,coffee query {i},broad,,\n" for i in range(20)) + \
        "s_1,skincare,skincare query,broad,,\n"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        load_queries(write(tmp_path, rows))
    assert any("expected about 10.5" in str(x.message) for x in w)
