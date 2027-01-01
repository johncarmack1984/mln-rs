// Style sources, the JSON they report, and the settings that their JSON
// doesn't fix.
//
// URL sources start loading as soon as they are added, so every case that adds
// one serves the suite's resources through a provider that fails the rest.

#include "support/style.h"
#include "support/test_support.h"

#define SOURCE_JSON_CAPACITY 1024

static void add_source_json(mln_map map, const char* id, const char* json) {
  MLN_TEST_AWAIT_OK(mln_map_add_style_source_json(
    map, mln_buffer_view_from_cstr(id), MLN_TEST_JSON_VALUE(mln_buffer_view_from_cstr(json)),
    &completion.descriptor, NULL
  ));
}

// The JSON of the source `id`, which must exist.
static void read_source(
  mln_map map, const char* id, char out[SOURCE_JSON_CAPACITY]
) {
  TEST_ASSERT_TRUE_MESSAGE(
    mln_test_style_read_source(map, id, out, SOURCE_JSON_CAPACITY), id
  );
}

static void a_source_reports_its_style_json(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  mln_test_style_serve(runtime, NULL, 0);

  add_source_json(
    map, "remote", "{\"type\":\"raster\",\"url\":\"fixture://tiles.json\"}"
  );
  add_source_json(
    map, "inline",
    "{\"type\":\"vector\",\"attribution\":\"Fixture "
    "tiles\",\"tiles\":[\"fixture://a/{z}/{x}/{y}.mvt\",\"fixture://b/{z}/{x}/"
    "{y}.mvt\"]}"
  );
  add_source_json(
    map, "geojson",
    "{\"type\":\"geojson\",\"data\":\"fixture://first.geojson\"}"
  );
  MLN_TEST_AWAIT_OK(mln_map_set_geo_json_source_data(
    map, MLN_BUFFER_LITERAL("geojson"),
    MLN_TEST_JSON_URL(MLN_BUFFER_LITERAL("fixture://second.geojson")),
    &completion.descriptor, NULL
  ));

  char json[SOURCE_JSON_CAPACITY];
  // The TileJSON never loads, so the source has no attribution.
  read_source(map, "remote", json);
  TEST_ASSERT_EQUAL_STRING(
    "{\"type\":\"raster\",\"url\":\"fixture://tiles.json\",\"tileSize\":512}",
    json
  );
  read_source(map, "inline", json);
  TEST_ASSERT_EQUAL_STRING(
    "{\"type\":\"vector\",\"tiles\":[\"fixture://a/{z}/{x}/{y}.mvt\","
    "\"fixture://b/{z}/{x}/{y}.mvt\"],\"attribution\":\"Fixture tiles\"}",
    json
  );
  read_source(map, "geojson", json);
  TEST_ASSERT_NOT_NULL_MESSAGE(
    strstr(json, "\"data\":\"fixture://second.geojson\""), json
  );
  TEST_ASSERT_FALSE(mln_test_style_source_exists(map, "missing"));

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Sources whose JSON round-trips: what a source reports adds a source that
// reports the same.
static const char* const round_trip_sources[] = {
  "{\"type\":\"geojson\",\"data\":{\"type\":\"FeatureCollection\","
  "\"features\":[]},\"minzoom\":3,\"maxzoom\":12,\"buffer\":64,"
  "\"tolerance\":0.5,\"cluster\":true,\"clusterRadius\":40,"
  "\"clusterMaxZoom\":10,\"clusterMinPoints\":3,"
  "\"clusterProperties\":{\"total\":[\"+\",[\"get\",\"weight\"]]},"
  "\"filter\":[\"==\",[\"get\",\"kind\"],\"a\"],\"attribution\":\"Points\"}",
  "{\"type\":\"raster-dem\",\"tiles\":[\"fixture://dem/{z}/{x}/{y}.png\"],"
  "\"encoding\":\"custom\",\"redFactor\":0.1,\"greenFactor\":2,"
  "\"blueFactor\":3,\"baseShift\":100,\"tileSize\":256}",
  "{\"type\":\"vector\",\"tiles\":[\"fixture://a/{z}/{x}/{y}.mvt\"],"
  "\"scheme\":\"tms\",\"bounds\":[-10,-20,30,40],\"encoding\":\"mlt\","
  "\"promoteId\":{\"roads\":\"osm_id\"}}",
  "{\"type\":\"image\",\"coordinates\":[[2,1],[3,1],[3,0],[2,0]]}",
};

static void a_sources_json_adds_the_same_source(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  mln_test_style_serve(runtime, NULL, 0);
  for (size_t index = 0;
       index < sizeof(round_trip_sources) / sizeof(round_trip_sources[0]);
       index += 1) {
    add_source_json(map, "original", round_trip_sources[index]);
    char reported[SOURCE_JSON_CAPACITY];
    read_source(map, "original", reported);
    add_source_json(map, "copy", reported);
    char copied[SOURCE_JSON_CAPACITY];
    read_source(map, "copy", copied);
    TEST_ASSERT_EQUAL_STRING_MESSAGE(
      reported, copied, round_trip_sources[index]
    );
    MLN_TEST_AWAIT_OK(mln_map_remove_style_source(
      map, MLN_BUFFER_LITERAL("original"), &completion.descriptor, NULL
    ));
    MLN_TEST_AWAIT_OK(mln_map_remove_style_source(
      map, MLN_BUFFER_LITERAL("copy"), &completion.descriptor, NULL
    ));
  }
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// A GeoJSON source keeps the attribution it was added with when new data
// replaces its data, and omits `data` from its JSON, which still adds a source.
static void geojson_data_set_through_the_api_leaves_the_sources_json(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  add_source_json(
    map, "attributed",
    "{\"type\":\"geojson\",\"data\":{\"type\":\"FeatureCollection\","
    "\"features\":[]},\"attribution\":\"Fixture data\"}"
  );
  MLN_TEST_AWAIT_OK(mln_map_set_geo_json_source_data(
    map, MLN_BUFFER_LITERAL("attributed"),
    MLN_TEST_JSON_TEXT(
      MLN_BUFFER_LITERAL("{\"type\":\"Point\",\"coordinates\":[0,0]}")
    ),
    &completion.descriptor, NULL
  ));
  char json[SOURCE_JSON_CAPACITY];
  read_source(map, "attributed", json);
  TEST_ASSERT_NOT_NULL_MESSAGE(
    strstr(json, "\"attribution\":\"Fixture data\""), json
  );
  TEST_ASSERT_NULL_MESSAGE(strstr(json, "\"data\""), json);
  add_source_json(map, "readded", json);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void sources_list_in_style_order_with_their_json(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_style_serve(runtime, NULL, 0);
  mln_test_load_style_and_wait(
    map,
    MLN_BUFFER_LITERAL(
      "{\"version\":8,\"sources\":{\"first\":" MLN_TEST_EMPTY_GEOJSON_SOURCE
      ",\"second\":" MLN_TEST_EMPTY_GEOJSON_SOURCE "},\"layers\":[]}"
    )
  );
  add_source_json(
    map, "third",
    "{\"type\":\"vector\",\"attribution\":\"Third "
    "tiles\",\"tiles\":[\"fixture://tiles/{z}/{x}/{y}\"]}"
  );
  MLN_TEST_AWAIT_OK(mln_map_remove_style_source(
    map, MLN_BUFFER_LITERAL("first"), &completion.descriptor, NULL
  ));

  mln_test_completion listed = mln_test_completion_buffer_view();
  MLN_TEST_OK(mln_map_list_style_sources(map, &listed.descriptor, NULL));
  char list[2 * SOURCE_JSON_CAPACITY];
  bool found = false;
  MLN_TEST_OK(mln_test_style_finish_text(&listed, list, sizeof(list), &found));
  TEST_ASSERT_TRUE(found);

  char second[SOURCE_JSON_CAPACITY];
  char third[SOURCE_JSON_CAPACITY];
  read_source(map, "second", second);
  read_source(map, "third", third);
  char expected[2 * SOURCE_JSON_CAPACITY];
  snprintf(
    expected, sizeof(expected), "{\"second\":%s,\"third\":%s}", second, third
  );
  TEST_ASSERT_EQUAL_STRING(expected, list);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static mln_style_source_options source_options(
  bool is_volatile, bool synchronous_tiling
) {
  return (mln_style_source_options){
    .size = sizeof(mln_style_source_options),
    .fields = MLN_STYLE_SOURCE_OPTION_VOLATILE |
              MLN_STYLE_SOURCE_OPTION_SYNCHRONOUS_TILING,
    .is_volatile = is_volatile,
    .synchronous_tiling = synchronous_tiling,
  };
}

static bool source_json_contains(
  mln_map map, const char* id, const char* fragment
) {
  char json[SOURCE_JSON_CAPACITY];
  read_source(map, id, json);
  return strstr(json, fragment) != NULL;
}

// The settings change together, or not at all, and show in the source's JSON.
static void source_options_change_together_or_not_at_all(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  const mln_buffer_view points = MLN_BUFFER_LITERAL("points");
  const mln_buffer_view vector = MLN_BUFFER_LITERAL("vector");
  add_source_json(map, "points", MLN_TEST_EMPTY_GEOJSON_SOURCE);
  add_source_json(
    map, "vector",
    "{\"type\":\"vector\",\"tiles\":[\"fixture://tiles/{z}/{x}/{y}\"]}"
  );

  mln_style_source_options options = source_options(true, true);
  MLN_TEST_AWAIT_OK(mln_map_set_style_source_options(
    map, points, &options, &completion.descriptor, NULL
  ));
  TEST_ASSERT_TRUE(source_json_contains(map, "points", "\"volatile\":true"));
  TEST_ASSERT_TRUE(
    source_json_contains(map, "points", "\"synchronousUpdate\":true")
  );
  options = source_options(false, false);
  MLN_TEST_AWAIT_OK(mln_map_set_style_source_options(
    map, points, &options, &completion.descriptor, NULL
  ));
  TEST_ASSERT_FALSE(source_json_contains(map, "points", "\"volatile\""));
  TEST_ASSERT_TRUE(
    source_json_contains(map, "points", "\"synchronousUpdate\":false")
  );

  // Synchronous tiling belongs to GeoJSON sources, so the volatility that
  // comes with it doesn't change either.
  options = source_options(true, true);
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "not a GeoJSON source",
    mln_map_set_style_source_options(
      map, vector, &options, &completion.descriptor, NULL
    )
  );
  TEST_ASSERT_FALSE(source_json_contains(map, "vector", "\"volatile\""));
  options.fields = MLN_STYLE_SOURCE_OPTION_VOLATILE;
  MLN_TEST_AWAIT_OK(mln_map_set_style_source_options(
    map, vector, &options, &completion.descriptor, NULL
  ));
  TEST_ASSERT_TRUE(source_json_contains(map, "vector", "\"volatile\":true"));

  options.fields = 1U << 31U;
  MLN_TEST_EXPECT_COMMAND_REJECTED(
    "unknown bits",
    mln_map_set_style_source_options(
      map, vector, &options, &completion.descriptor, MLN_TEST_DIAGNOSTIC
    )
  );

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void an_in_use_source_removal_fails_and_leaves_the_source(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  const mln_buffer_view in_use = MLN_BUFFER_LITERAL("in-use");
  add_source_json(map, "in-use", MLN_TEST_EMPTY_GEOJSON_SOURCE);
  MLN_TEST_AWAIT_OK(mln_map_add_style_layer_json(
    map,
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL(
      "{\"id\":\"user\",\"type\":\"circle\",\"source\":\"in-use\"}"
    )),
    MLN_BUFFER_LITERAL(""), &completion.descriptor, NULL
  ));

  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_STATE, "source \"in-use\" is used by layer \"user\"",
    mln_map_remove_style_source(map, in_use, &completion.descriptor, NULL)
  );
  TEST_ASSERT_TRUE(mln_test_style_source_exists(map, "in-use"));

  MLN_TEST_AWAIT_OK(mln_map_remove_style_layer(
    map, MLN_BUFFER_LITERAL("user"), &completion.descriptor, NULL
  ));
  MLN_TEST_AWAIT_OK(
    mln_map_remove_style_source(map, in_use, &completion.descriptor, NULL)
  );
  TEST_ASSERT_FALSE(mln_test_style_source_exists(map, "in-use"));
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static const mln_lat_lng moved[4] = {{5, 6}, {5, 7}, {4, 7}, {4, 6}};
static const uint8_t pixels[16] = {
  255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
};

static mln_premultiplied_rgba8_image two_by_two(void) {
  return (mln_premultiplied_rgba8_image){
    .size = sizeof(mln_premultiplied_rgba8_image),
    .width = 2,
    .height = 2,
    .stride = 8,
    .pixels = pixels,
    .byte_length = sizeof(pixels),
  };
}

// Image source options that the update must refuse, and a fragment of the
// diagnostic.
typedef struct image_source_case {
  const char* fragment;
  mln_image_source_options options;
} image_source_case;

// An image source added without a URL takes its corners, its image and its URL
// from updates, which report in its JSON.
static void image_sources_take_corners_images_and_urls(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  mln_test_style_serve(runtime, NULL, 0);
  const mln_buffer_view image_source = MLN_BUFFER_LITERAL("image");
  add_source_json(
    map, "image",
    "{\"type\":\"image\",\"coordinates\":[[2,1],[3,1],[3,0],[2,0]]}"
  );
  char json[SOURCE_JSON_CAPACITY];
  read_source(map, "image", json);
  TEST_ASSERT_EQUAL_STRING(
    "{\"type\":\"image\",\"coordinates\":[[2.0,1.0],[3.0,1.0],[3.0,0.0],[2.0,"
    "0.0]]}",
    json
  );

  mln_image_source_options options = {
    .size = sizeof(mln_image_source_options),
    .fields =
      MLN_IMAGE_SOURCE_OPTION_COORDINATES | MLN_IMAGE_SOURCE_OPTION_IMAGE,
    .coordinates = moved,
    .coordinate_count = 4,
    .image = two_by_two(),
  };
  MLN_TEST_AWAIT_OK(mln_map_update_image_source(
    map, image_source, &options, &completion.descriptor, NULL
  ));
  read_source(map, "image", json);
  TEST_ASSERT_EQUAL_STRING(
    "{\"type\":\"image\",\"coordinates\":[[6.0,5.0],[7.0,5.0],[7.0,4.0],[6.0,"
    "4.0]]}",
    json
  );
  // A URL replaces the image, and the corners stay.
  options = (mln_image_source_options){
    .size = sizeof(mln_image_source_options),
    .fields = MLN_IMAGE_SOURCE_OPTION_URL,
    .url = MLN_BUFFER_LITERAL("fixture://image.png"),
  };
  MLN_TEST_AWAIT_OK(mln_map_update_image_source(
    map, image_source, &options, &completion.descriptor, NULL
  ));
  read_source(map, "image", json);
  TEST_ASSERT_EQUAL_STRING(
    "{\"type\":\"image\",\"url\":\"fixture://image.png\",\"coordinates\":[["
    "6.0,5.0],[7.0,5.0],[7.0,4.0],[6.0,4.0]]}",
    json
  );

  mln_premultiplied_rgba8_image short_image = two_by_two();
  short_image.byte_length = 15;
  const image_source_case refused[] = {
    {"must not set both a url and an image",
     {.size = sizeof(mln_image_source_options),
      .fields = MLN_IMAGE_SOURCE_OPTION_URL | MLN_IMAGE_SOURCE_OPTION_IMAGE,
      .url = MLN_BUFFER_LITERAL("fixture://image.png"),
      .image = two_by_two()}},
    {"coordinate_count must be 4",
     {.size = sizeof(mln_image_source_options),
      .fields = MLN_IMAGE_SOURCE_OPTION_COORDINATES,
      .coordinates = moved,
      .coordinate_count = 3}},
    {"byte_length is too small",
     {.size = sizeof(mln_image_source_options),
      .fields = MLN_IMAGE_SOURCE_OPTION_IMAGE,
      .image = short_image}},
    {"url must not be empty",
     {.size = sizeof(mln_image_source_options),
      .fields = MLN_IMAGE_SOURCE_OPTION_URL}},
    {"unknown bits",
     {.size = sizeof(mln_image_source_options), .fields = 1U << 31U}},
  };
  for (size_t index = 0; index < sizeof(refused) / sizeof(refused[0]);
       index += 1) {
    MLN_TEST_EXPECT_COMMAND_REJECTED(
      refused[index].fragment, mln_map_update_image_source(
                                 map, image_source, &refused[index].options,
                                 &completion.descriptor, MLN_TEST_DIAGNOSTIC
                               )
    );
  }

  options = (mln_image_source_options){
    .size = sizeof(mln_image_source_options),
    .fields = MLN_IMAGE_SOURCE_OPTION_COORDINATES,
    .coordinates = moved,
    .coordinate_count = 4,
  };
  add_source_json(map, "geojson", MLN_TEST_EMPTY_GEOJSON_SOURCE);
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "not an image source",
    mln_map_update_image_source(
      map, MLN_BUFFER_LITERAL("geojson"), &options, &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, "source \"missing\" does not exist",
    mln_map_update_image_source(
      map, MLN_BUFFER_LITERAL("missing"), &options, &completion.descriptor, NULL
    )
  );

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void video_sources_play_pause_seek_and_move(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  mln_test_style_serve(runtime, NULL, 0);
  const mln_buffer_view video = MLN_BUFFER_LITERAL("video");
  const mln_buffer_view geojson = MLN_BUFFER_LITERAL("geojson");
  add_source_json(
    map, "video",
    "{\"type\":\"video\",\"urls\":[\"fixture://video.mp4\"],"
    "\"coordinates\":[[2,1],[3,1],[3,0],[2,0]]}"
  );
  char json[SOURCE_JSON_CAPACITY];
  read_source(map, "video", json);
  TEST_ASSERT_NOT_NULL_MESSAGE(strstr(json, "fixture://video.mp4"), json);

  mln_video_source_options pause_and_seek = {
    .size = sizeof(pause_and_seek),
    .fields = MLN_VIDEO_SOURCE_OPTION_PLAYBACK
            | MLN_VIDEO_SOURCE_OPTION_POSITION_MS,
    .playback = MLN_VIDEO_PLAYBACK_PAUSED,
    .position_ms = 1500.0,
  };

  const mln_lat_lng moved[4] = {{5, 6}, {5, 7}, {4, 7}, {4, 6}};
  mln_video_source_options move_only = {
    .size = sizeof(move_only),
    .fields = MLN_VIDEO_SOURCE_OPTION_COORDINATES,
    .coordinates = moved,
    .coordinate_count = 4,
  };
  MLN_TEST_AWAIT_OK(mln_map_update_video_source(
    map, video, &move_only, &completion.descriptor, NULL
  ));
  read_source(map, "video", json);
  TEST_ASSERT_NOT_NULL_MESSAGE(strstr(json, "\"coordinates\":[[6.0,5.0]"), json);

  mln_completion discard = mln_test_discard_completion();
  mln_video_source_options negative_seek = {
    .size = sizeof(negative_seek),
    .fields = MLN_VIDEO_SOURCE_OPTION_POSITION_MS,
    .position_ms = -1.0,
  };
  MLN_TEST_INVALID(mln_map_update_video_source(
    map, video, &negative_seek, &discard, NULL
  ));
  add_source_json(map, "geojson", MLN_TEST_EMPTY_GEOJSON_SOURCE);
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "not a video source",
    mln_map_update_video_source(
      map, geojson, &pause_and_seek, &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, "source \"missing\" does not exist",
    mln_map_update_video_source(
      map, MLN_BUFFER_LITERAL("missing"), &move_only, &completion.descriptor,
      NULL
    )
  );

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(a_source_reports_its_style_json);
  RUN_TEST(a_sources_json_adds_the_same_source);
  RUN_TEST(geojson_data_set_through_the_api_leaves_the_sources_json);
  RUN_TEST(sources_list_in_style_order_with_their_json);
  RUN_TEST(source_options_change_together_or_not_at_all);
  RUN_TEST(an_in_use_source_removal_fails_and_leaves_the_source);
  RUN_TEST(image_sources_take_corners_images_and_urls);
  RUN_TEST(video_sources_play_pause_seek_and_move);
}
