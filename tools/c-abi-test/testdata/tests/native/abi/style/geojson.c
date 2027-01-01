// GeoJSON sources and the data they hold.

#include "support/style.h"
#include "support/test_support.h"

// One point at the map's center, named so a query can tell datasets apart.
#define POINT_COLLECTION(name)                                           \
  "{\"type\":\"FeatureCollection\",\"features\":[{\"type\":\"Feature\"," \
  "\"geometry\":{\"type\":\"Point\",\"coordinates\":[0,0]},"             \
  "\"properties\":{\"name\":\"" name "\"}}]}"

#define EMPTY_COLLECTION "{\"type\":\"FeatureCollection\",\"features\":[]}"

// Adds a GeoJSON source named `id` with no features and `options`, members of
// its JSON such as `"cluster":true`, or the defaults when null.
static void add_source(mln_map map, const char* id, const char* options) {
  char json[256];
  snprintf(
    json, sizeof(json), "{\"type\":\"geojson\",\"data\":%s%s%s}",
    EMPTY_COLLECTION, options == NULL ? "" : ",", options == NULL ? "" : options
  );
  MLN_TEST_AWAIT_OK(mln_map_add_style_source_json(
    map, mln_buffer_view_from_cstr(id), MLN_TEST_JSON_VALUE(mln_buffer_view_from_cstr(json)),
    &completion.descriptor, NULL
  ));
}

static void set_data(mln_map map, const char* id, const char* json) {
  MLN_TEST_AWAIT_OK(mln_map_set_geo_json_source_data(
    map, mln_buffer_view_from_cstr(id),
    MLN_TEST_JSON_TEXT(mln_buffer_view_from_cstr(json)), &completion.descriptor,
    NULL
  ));
}

// Adds a circle layer that draws `source`, so the source's tiles render.
static void draw_source(mln_map map, const char* source) {
  char layer[160];
  snprintf(
    layer, sizeof(layer),
    "{\"id\":\"%s-dots\",\"type\":\"circle\",\"source\":\"%s\"}", source, source
  );
  MLN_TEST_AWAIT_OK(mln_map_add_style_layer_json(
    map, MLN_TEST_JSON_VALUE(mln_buffer_view_from_cstr(layer)), MLN_BUFFER_LITERAL(""),
    &completion.descriptor, NULL
  ));
}

typedef struct source_query {
  const mln_test_render_fixture* fixture;
  const char* const* sources;
  size_t source_count;
  // The features each source must hold, and text the first must contain.
  size_t count;
  const char* text;
} source_query;

static bool sources_hold_the_features(void* context) {
  const source_query* query = context;
  for (size_t index = 0; index < query->source_count; index += 1) {
    const mln_test_feature_list list =
      mln_test_style_query_source(query->fixture, query->sources[index], NULL);
    if (
      list.status != MLN_STATUS_OK || list.count != query->count ||
      (query->text != NULL &&
       strstr(list.features[0].feature, query->text) == NULL)
    ) {
      return false;
    }
  }
  return true;
}

static const char trailing_bytes[] = EMPTY_COLLECTION "garbage";
static const char embedded_nul[] = EMPTY_COLLECTION "\0garbage";
static const char point_and_collection[] =
  "{\"type\":\"FeatureCollection\",\"features\":["
  "{\"type\":\"Feature\",\"geometry\":{\"type\":\"Point\","
  "\"coordinates\":[-122.5,37.7]},\"properties\":{}},"
  "{\"type\":\"Feature\",\"geometry\":{\"type\":\"GeometryCollection\","
  "\"geometries\":[{\"type\":\"Point\",\"coordinates\":[-122.4,37.8]}]},"
  "\"properties\":{}}]}";
static const char bare_point[] =
  "{\"type\":\"Point\",\"coordinates\":[-122.5,37.7]}";
static const char single_feature[] =
  "{\"type\":\"Feature\",\"geometry\":{\"type\":\"Point\","
  "\"coordinates\":[-122.5,37.7]},\"properties\":{}}";

// Data that a source must refuse, and fragments of the diagnostic.
typedef struct geojson_data_case {
  const char* label;
  const char* source;
  const char* data;
  // Bytes of `data` to pass, or 0 for its length.
  size_t size;
  const char* fragments[3];
} geojson_data_case;

// Supercluster reads every feature geometry as a point, and the library
// clusters feature collections only, so a clustered source refuses anything
// else up front, naming the feature and the constraint.
static const geojson_data_case geojson_data_cases[] = {
  {"bytes after the document", "plain", trailing_bytes, 0, {"not valid JSON"}},
  {"an embedded NUL", "plain", embedded_nul, sizeof(embedded_nul) - 1, {NULL}},
  {"a clustered line string",
   "clustered",
   "{\"type\":\"FeatureCollection\",\"features\":[{\"type\":\"Feature\","
   "\"geometry\":{\"type\":\"LineString\",\"coordinates\":[[0,0],[1,1]]},"
   "\"properties\":{}}]}",
   0,
   {"LineString"}},
  {"a clustered geometry collection",
   "clustered",
   point_and_collection,
   0,
   {"point geometry on every feature", "feature 1", "GeometryCollection"}},
  {"a clustered bare geometry",
   "clustered",
   bare_point,
   0,
   {"requires a feature collection", "a bare geometry"}},
  {"a clustered single feature",
   "clustered",
   single_feature,
   0,
   {"a single feature"}},
};

// A source checks new data against its own options, and keeps the data it
// holds when it refuses new data.
static void a_source_validates_data_with_its_options(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  add_source(map, "plain", NULL);
  add_source(map, "clustered", "\"cluster\":true");
  set_data(map, "plain", POINT_COLLECTION("kept"));
  set_data(map, "clustered", POINT_COLLECTION("kept"));

  for (size_t index = 0;
       index < sizeof(geojson_data_cases) / sizeof(geojson_data_cases[0]);
       index += 1) {
    const geojson_data_case* row = &geojson_data_cases[index];
    const size_t size = row->size == 0 ? strlen(row->data) : row->size;
    mln_test_completion completion = mln_test_completion_default(0);
    TEST_ASSERT_EQUAL_INT_MESSAGE(
      MLN_STATUS_OK,
      mln_map_set_geo_json_source_data(
        map, mln_buffer_view_from_cstr(row->source),
        MLN_TEST_JSON_TEXT(mln_test_buffer_view(row->data, size)),
        &completion.descriptor, NULL
      ),
      row->label
    );
    TEST_ASSERT_EQUAL_INT_MESSAGE(
      MLN_STATUS_INVALID_ARGUMENT, mln_test_completion_finish(&completion),
      row->label
    );
    for (size_t fragment = 0; fragment < 3; fragment += 1) {
      if (row->fragments[fragment] != NULL) {
        TEST_ASSERT_NOT_NULL_MESSAGE(
          strstr(
            mln_test_completion_diagnostic(&completion),
            row->fragments[fragment]
          ),
          row->label
        );
      }
    }
    mln_test_completion_destroy(&completion);
  }

  // The clustering constraints belong to clustering alone, so the same data
  // tiles fine without it, and an empty collection carries nothing to cluster.
  set_data(map, "plain", point_and_collection);
  set_data(map, "plain", bare_point);
  set_data(map, "plain", single_feature);
  set_data(map, "clustered", EMPTY_COLLECTION);
  set_data(map, "clustered", POINT_COLLECTION("kept"));

  // A document without text or a URL, or of a kind the library doesn't know,
  // is refused before it reaches the source.
  static const uint8_t empty_collection_wire[] = {
    7,   2,   4,   't', 'y', 'p', 'e', 5,   17,  'F', 'e', 'a', 't',
    'u', 'r', 'e', 'C', 'o', 'l', 'l', 'e', 'c', 't', 'i', 'o', 'n',
    8,   'f', 'e', 'a', 't', 'u', 'r', 'e', 's', 6,   0,
  };
  MLN_TEST_AWAIT_OK(mln_map_set_geo_json_source_data(
    map, MLN_BUFFER_LITERAL("plain"),
    MLN_TEST_JSON_WIRE(
      mln_test_buffer_view(empty_collection_wire, sizeof(empty_collection_wire))
    ),
    &completion.descriptor, NULL
  ));

  const mln_json_document unknown_kind = {
    .size = sizeof(mln_json_document),
    .kind = 0,
  };
  const struct {
    const mln_json_document* data;
    const char* fragment;
  } refused_documents[] = {
    {MLN_TEST_JSON_TEXT(MLN_BUFFER_LITERAL("")), "data text must not be empty"},
    {MLN_TEST_JSON_URL(MLN_BUFFER_LITERAL("")), "data URL must not be empty"},
    {MLN_TEST_JSON_WIRE(MLN_BUFFER_LITERAL("")),
     "data wire bytes must not be empty"},
    {&unknown_kind, "data kind is invalid"},
  };
  for (size_t index = 0;
       index < sizeof(refused_documents) / sizeof(refused_documents[0]);
       index += 1) {
    MLN_TEST_EXPECT_COMMAND_REJECTED(
      refused_documents[index].fragment,
      mln_map_set_geo_json_source_data(
        map, MLN_BUFFER_LITERAL("plain"), refused_documents[index].data,
        &completion.descriptor, MLN_TEST_DIAGNOSTIC
      )
    );
  }
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, "does not exist",
    mln_map_set_geo_json_source_data(
      map, MLN_BUFFER_LITERAL("missing"),
      MLN_TEST_JSON_TEXT(MLN_BUFFER_LITERAL(EMPTY_COLLECTION)),
      &completion.descriptor, NULL
    )
  );
  MLN_TEST_AWAIT_OK(mln_map_add_style_source_json(
    map, MLN_BUFFER_LITERAL("raster"),
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL(
      "{\"type\":\"raster\",\"tiles\":[\"fixture://{z}/{x}/{y}.png\"]}"
    )),
    &completion.descriptor, NULL
  ));
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "is not a GeoJSON source",
    mln_map_set_geo_json_source_data(
      map, MLN_BUFFER_LITERAL("raster"),
      MLN_TEST_JSON_TEXT(MLN_BUFFER_LITERAL(EMPTY_COLLECTION)),
      &completion.descriptor, NULL
    )
  );

  mln_test_render_fixture fixture = {0};
  draw_source(map, "plain");
  draw_source(map, "clustered");
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_offscreen(map, &fixture));
  static const char* const sources[] = {"clustered"};
  source_query query = {
    .fixture = &fixture,
    .sources = sources,
    .source_count = 1,
    .count = 1,
    .text = "\"name\":\"kept\"",
  };
  TEST_ASSERT_TRUE(mln_test_style_render_until(
    &fixture, sources_hold_the_features, &query, "the kept feature"
  ));

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Data set on one source after another shows the newest data, whichever
// earlier data the source skipped.
static void a_source_shows_the_newest_data(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  add_source(map, "points", NULL);
  draw_source(map, "points");

  mln_test_completion first = mln_test_completion_default(0);
  mln_test_completion middle = mln_test_completion_default(0);
  mln_test_completion last = mln_test_completion_default(0);
  MLN_TEST_OK(mln_map_set_geo_json_source_data(
    map, MLN_BUFFER_LITERAL("points"),
    MLN_TEST_JSON_TEXT(MLN_BUFFER_LITERAL(POINT_COLLECTION("first"))),
    &first.descriptor, NULL
  ));
  MLN_TEST_OK(mln_map_set_geo_json_source_data(
    map, MLN_BUFFER_LITERAL("points"),
    MLN_TEST_JSON_TEXT(MLN_BUFFER_LITERAL(POINT_COLLECTION("middle"))),
    &middle.descriptor, NULL
  ));
  MLN_TEST_OK(mln_map_set_geo_json_source_data(
    map, MLN_BUFFER_LITERAL("points"),
    MLN_TEST_JSON_TEXT(MLN_BUFFER_LITERAL(POINT_COLLECTION("last"))),
    &last.descriptor, NULL
  ));
  // The first data has nothing to wait behind, and nothing replaces the last.
  // The middle data shows unless the last replaced it while it waited.
  TEST_ASSERT_EQUAL_INT(MLN_STATUS_OK, mln_test_completion_settle(&first));
  const mln_status middle_status = mln_test_completion_settle(&middle);
  TEST_ASSERT_TRUE_MESSAGE(
    middle_status == MLN_STATUS_OK || middle_status == MLN_STATUS_CANCELLED,
    "the middle data shows or is replaced"
  );
  TEST_ASSERT_EQUAL_INT(MLN_STATUS_OK, mln_test_completion_settle(&last));

  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_offscreen(map, &fixture));
  static const char* const sources[] = {"points"};
  source_query query = {
    .fixture = &fixture,
    .sources = sources,
    .source_count = 1,
    .count = 1,
    .text = "\"name\":\"last\"",
  };
  TEST_ASSERT_TRUE(mln_test_style_render_until(
    &fixture, sources_hold_the_features, &query, "the last feature"
  ));

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Renders the points in a source with `options` and waits until the source
// holds `count` features, the first of which contains `text` when it is
// non-null.
static void render_points(
  const char* points, const char* options, size_t count, const char* text
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  add_source(map, "points", options);
  set_data(map, "points", points);
  draw_source(map, "points");

  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_offscreen(map, &fixture));
  static const char* const sources[] = {"points"};
  source_query query = {
    .fixture = &fixture,
    .sources = sources,
    .source_count = 1,
    .count = count,
    .text = text,
  };
  TEST_ASSERT_TRUE(mln_test_style_render_until(
    &fixture, sources_hold_the_features, &query, "clustered source"
  ));

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Two points 11.25 degrees apart lie 16 pixels apart at zoom 0, because GeoJSON
// sources cluster on a fixed 512-pixel tile: a 15-pixel radius leaves them
// apart and a 17-pixel one joins them, unless the cluster needs more points
// than there are.
static void clustering_fields_decide_which_points_the_source_holds(void) {
  static const char points[] =
    "{\"type\":\"FeatureCollection\",\"features\":["
    "{\"type\":\"Feature\",\"geometry\":{\"type\":\"Point\","
    "\"coordinates\":[0,0]},\"properties\":{}},"
    "{\"type\":\"Feature\",\"geometry\":{\"type\":\"Point\","
    "\"coordinates\":[11.25,0]},\"properties\":{}}]}";
  render_points(
    points, "\"cluster\":true,\"clusterMinPoints\":2,\"clusterRadius\":15", 2,
    NULL
  );
  render_points(
    points, "\"cluster\":true,\"clusterMinPoints\":2,\"clusterRadius\":17", 1,
    "\"point_count\":2"
  );
  render_points(
    points, "\"cluster\":true,\"clusterMinPoints\":3,\"clusterRadius\":17", 2,
    NULL
  );
}

static void a_url_source_loads_through_the_resource_provider(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  // Static, because a failing case leaves the provider running until the
  // harness reclaims the runtime.
  static mln_test_style_route routes[] = {
    {.url = "fixture://first.geojson", .body = POINT_COLLECTION("first")},
    {.url = "fixture://second.geojson", .body = POINT_COLLECTION("second")},
  };
  mln_test_style_serve(runtime, routes, 2);
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  MLN_TEST_AWAIT_OK(mln_map_add_style_source_json(
    map, MLN_BUFFER_LITERAL("points"),
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL(
      "{\"type\":\"geojson\",\"data\":\"fixture://first.geojson\"}"
    )),
    &completion.descriptor, NULL
  ));
  draw_source(map, "points");

  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_offscreen(map, &fixture));
  static const char* const sources[] = {"points"};
  source_query query = {
    .fixture = &fixture,
    .sources = sources,
    .source_count = 1,
    .count = 1,
    .text = "\"name\":\"first\"",
  };
  TEST_ASSERT_TRUE(mln_test_style_render_until(
    &fixture, sources_hold_the_features, &query, "the first URL's feature"
  ));
  TEST_ASSERT_EQUAL_INT(1, atomic_load(&routes[0].requests));

  MLN_TEST_AWAIT_OK(mln_map_set_geo_json_source_data(
    map, MLN_BUFFER_LITERAL("points"),
    MLN_TEST_JSON_URL(MLN_BUFFER_LITERAL("fixture://second.geojson")),
    &completion.descriptor, NULL
  ));
  query.text = "\"name\":\"second\"";
  TEST_ASSERT_TRUE(mln_test_style_render_until(
    &fixture, sources_hold_the_features, &query, "the second URL's feature"
  ));
  TEST_ASSERT_EQUAL_INT(1, atomic_load(&routes[1].requests));

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(a_source_validates_data_with_its_options);
  RUN_TEST(a_source_shows_the_newest_data);
  RUN_TEST(clustering_fields_decide_which_points_the_source_holds);
  RUN_TEST(a_url_source_loads_through_the_resource_provider);
}
