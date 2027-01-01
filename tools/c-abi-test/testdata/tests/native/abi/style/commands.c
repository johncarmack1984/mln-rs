// Style command semantics shared by every style edit, and the style-wide values
// that belong to no layer.

#include <math.h>
#include <string.h>

#include "support/style.h"
#include "support/test_support.h"

static bool image_exists(mln_map map, const char* id) {
  mln_test_completion completion =
    mln_test_completion_default(sizeof(mln_style_image_info));
  MLN_TEST_OK(mln_map_get_style_image(
    map, mln_buffer_view_from_cstr(id), &completion.descriptor, NULL
  ));
  mln_style_image_info result;
  bool found = false;
  MLN_TEST_OK(mln_test_completion_finish_optional(
    &completion, &result, sizeof(result), &found
  ));
  return found;
}

static void style_commands_copy_inputs_and_fail_on_duplicate_or_missing_ids(
  void
) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  char id[] = "owned-source";
  char json[sizeof(MLN_TEST_EMPTY_GEOJSON_SOURCE)];
  memcpy(json, MLN_TEST_EMPTY_GEOJSON_SOURCE, sizeof(json));
  mln_test_completion add = mln_test_completion_default(0);
  MLN_TEST_OK(mln_map_add_style_source_json(
    map, mln_buffer_view_from_cstr(id), MLN_TEST_JSON_VALUE(mln_buffer_view_from_cstr(json)),
    &add.descriptor, NULL
  ));
  // The command copied both inputs before it returned.
  memset(id, 'x', strlen(id));
  memset(json, ' ', strlen(json));
  MLN_TEST_OK(mln_test_completion_settle(&add));
  TEST_ASSERT_TRUE(mln_test_style_source_exists(map, "owned-source"));

  const mln_buffer_view source = MLN_BUFFER_LITERAL("owned-source");
  const mln_buffer_view empty_source =
    MLN_BUFFER_LITERAL(MLN_TEST_EMPTY_GEOJSON_SOURCE);
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_ALREADY_EXISTS, "source \"owned-source\" already exists",
    mln_map_add_style_source_json(
      map, source, MLN_TEST_JSON_VALUE(empty_source), &completion.descriptor, NULL
    )
  );
  MLN_TEST_AWAIT_OK(
    mln_map_remove_style_source(map, source, &completion.descriptor, NULL)
  );
  TEST_ASSERT_FALSE(mln_test_style_source_exists(map, "owned-source"));

  const uint8_t pixel[4] = {0, 0, 0, 0};
  mln_premultiplied_rgba8_image image = {
    .size = sizeof(mln_premultiplied_rgba8_image)
  };
  image.width = 1;
  image.height = 1;
  image.stride = 4;
  image.pixels = pixel;
  image.byte_length = sizeof(pixel);
  const mln_buffer_view doomed = MLN_BUFFER_LITERAL("doomed-image");
  MLN_TEST_AWAIT_OK(mln_map_set_style_image(
    map, doomed, &image, NULL, &completion.descriptor, NULL
  ));
  MLN_TEST_AWAIT_OK(
    mln_map_remove_style_image(map, doomed, &completion.descriptor, NULL)
  );
  TEST_ASSERT_FALSE(image_exists(map, "doomed-image"));
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, "style image \"doomed-image\" does not exist",
    mln_map_remove_style_image(map, doomed, &completion.descriptor, NULL)
  );

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void missing_style_ids_report_not_found(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_styled_map(runtime);
  const mln_buffer_view layer = MLN_BUFFER_LITERAL("absent-layer");
  const mln_buffer_view source = MLN_BUFFER_LITERAL("absent-source");
  const mln_buffer_view none = MLN_BUFFER_LITERAL("");
  const char* missing_layer = "layer \"absent-layer\" does not exist";
  const char* missing_source = "source \"absent-source\" does not exist";

  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_layer,
    mln_map_remove_style_layer(map, layer, &completion.descriptor, NULL)
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_layer,
    mln_map_move_style_layer(map, layer, none, &completion.descriptor, NULL)
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_layer,
    mln_map_set_style_layer_property(
      map, layer, MLN_BUFFER_LITERAL("circle-radius"), MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("4")),
      &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, "before_layer_id \"absent-layer\" does not exist",
    mln_map_add_style_layer_json(
      map,
      MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL(
        "{\"id\":\"backdrop\",\"type\":\"background\"}"
      )),
      layer, &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND,
    "layer \"hillshade\" uses source \"absent-source\", which does not exist",
    mln_map_add_style_layer_json(
      map,
      MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL(
        "{\"id\":\"hillshade\",\"type\":\"hillshade\",\"source\":\"absent-"
        "source\"}"
      )),
      none, &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_source,
    mln_map_remove_style_source(map, source, &completion.descriptor, NULL)
  );
  const mln_lat_lng corners[4] = {{1, 0}, {1, 1}, {0, 1}, {0, 0}};
  const mln_image_source_options image_source = {
    .size = sizeof(mln_image_source_options),
    .fields = MLN_IMAGE_SOURCE_OPTION_COORDINATES | MLN_IMAGE_SOURCE_OPTION_URL,
    .coordinates = corners,
    .coordinate_count = 4,
    .url = MLN_BUFFER_LITERAL("fixture://image.png"),
  };
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_source,
    mln_map_update_image_source(
      map, source, &image_source, &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_source,
    mln_map_set_geo_json_source_data(
      map, source,
      MLN_TEST_JSON_URL(MLN_BUFFER_LITERAL("fixture://points.geojson")),
      &completion.descriptor, NULL
    )
  );
  const mln_style_source_options source_options = {
    .size = sizeof(mln_style_source_options),
    .fields = MLN_STYLE_SOURCE_OPTION_VOLATILE |
              MLN_STYLE_SOURCE_OPTION_SYNCHRONOUS_TILING,
    .is_volatile = true,
    .synchronous_tiling = true,
  };
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_source,
    mln_map_set_style_source_options(
      map, source, &source_options, &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_source,
    mln_map_invalidate_source_tiles(
      map, source,
      &(mln_source_tile_selection){
        .size = sizeof(mln_source_tile_selection),
        .kind = MLN_SOURCE_TILE_SELECTION_KIND_TILE,
        .data.tile = (mln_canonical_tile_id){.z = 0, .x = 0, .y = 0}
      },
      &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_source,
    mln_map_invalidate_source_tiles(
      map, source,
      &(mln_source_tile_selection){
        .size = sizeof(mln_source_tile_selection),
        .kind = MLN_SOURCE_TILE_SELECTION_KIND_REGION,
        .data.region = (mln_lat_lng_bounds){{-1, -1}, {1, 1}}
      },
      &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_NOT_FOUND, missing_source,
    mln_map_invalidate_source_tiles(
      map, source,
      &(mln_source_tile_selection){
        .size = sizeof(mln_source_tile_selection),
        .kind = MLN_SOURCE_TILE_SELECTION_KIND_ALL
      },
      &completion.descriptor, NULL
    )
  );

  // A query of one attribute of a missing layer completes with
  // MLN_STATUS_NOT_FOUND too.
  MLN_TEST_AWAIT_COMMAND(
    MLN_STATUS_NOT_FOUND, mln_map_get_style_layer_property(
                            map, layer, MLN_BUFFER_LITERAL("circle-radius"),
                            &completion.descriptor, NULL
                          )
  );
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void read_global_state(mln_map map, char* out, size_t capacity) {
  mln_test_completion completion = mln_test_completion_buffer_view();
  MLN_TEST_OK(mln_map_get_global_state(map, &completion.descriptor, NULL));
  bool found = false;
  MLN_TEST_OK(mln_test_style_finish_text(&completion, out, capacity, &found));
  TEST_ASSERT_TRUE(found);
}

static void set_global_state(mln_map map, const char* value) {
  MLN_TEST_AWAIT_OK(mln_map_set_global_state_property(
    map, MLN_BUFFER_LITERAL("theme"), MLN_TEST_JSON_VALUE(mln_buffer_view_from_cstr(value)),
    &completion.descriptor, NULL
  ));
}

#define EXPECT_GLOBAL_STATE(expected, map)          \
  do {                                              \
    char state[128];                                \
    read_global_state((map), state, sizeof(state)); \
    TEST_ASSERT_EQUAL_STRING((expected), state);    \
  } while (false)

static void global_state_reads_back_defaults_and_set_properties(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_completion discard = mln_test_discard_completion();
  MLN_TEST_INVALID(mln_map_get_global_state(map, NULL, NULL));
  MLN_TEST_INVALID(mln_map_set_global_state_property(
    map, (mln_buffer_view){.data = NULL, .size = 1}, MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("true")),
    &discard, NULL
  ));
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_STATE, "style is not loaded",
    mln_map_set_global_state_property(
      map, MLN_BUFFER_LITERAL("theme"), MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("true")),
      &completion.descriptor, NULL
    )
  );

  static const char stateful_style[] =
    "{\"version\":8,\"sources\":{},\"layers\":[],"
    "\"state\":{\"theme\":{\"default\":\"light\"}}}";
  mln_test_load_style_and_wait(map, MLN_BUFFER_LITERAL(stateful_style));
  EXPECT_GLOBAL_STATE("{\"theme\":\"light\"}", map);
  set_global_state(map, "[\"dark\",{\"enabled\":true}]");
  EXPECT_GLOBAL_STATE("{\"theme\":[\"dark\",{\"enabled\":true}]}", map);
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "",
    mln_map_set_global_state_property(
      map, MLN_BUFFER_LITERAL("theme"), MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{not json")),
      &completion.descriptor, NULL
    )
  );
  EXPECT_GLOBAL_STATE("{\"theme\":[\"dark\",{\"enabled\":true}]}", map);
  set_global_state(map, "null");
  EXPECT_GLOBAL_STATE("{\"theme\":\"light\"}", map);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void read_loaded_style_json(mln_map map, char* out, size_t capacity) {
  mln_test_completion completion = mln_test_completion_buffer_view();
  MLN_TEST_OK(mln_map_get_loaded_style_json(map, &completion.descriptor, NULL));
  bool found = false;
  MLN_TEST_OK(mln_test_style_finish_text(&completion, out, capacity, &found));
  TEST_ASSERT_TRUE(found);
}

static void the_loaded_style_document_reads_back_as_loaded(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  char document[512];
  read_loaded_style_json(map, document, sizeof(document));
  TEST_ASSERT_EQUAL_STRING("", document);

  static const char named_style[] =
    "{\"version\":8,\"name\":\"loaded\",\"sources\":{},\"layers\":[]}";
  mln_test_load_style_and_wait(map, MLN_BUFFER_LITERAL(named_style));
  MLN_TEST_AWAIT_OK(mln_map_add_style_source_json(
    map, MLN_BUFFER_LITERAL("added-later"),
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL(MLN_TEST_EMPTY_GEOJSON_SOURCE)), &completion.descriptor,
    NULL
  ));
  read_loaded_style_json(map, document, sizeof(document));
  TEST_ASSERT_EQUAL_STRING(named_style, document);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Expects one root property's JSON, or "" when the style doesn't set it.
#define EXPECT_ROOT_PROPERTY(expected, map, name)                     \
  do {                                                                \
    mln_test_completion root = mln_test_completion_buffer_view();     \
    MLN_TEST_OK(mln_map_get_style_root_property(                      \
      (map), MLN_BUFFER_LITERAL(name), &root.descriptor, NULL         \
    ));                                                               \
    char value[128];                                                  \
    MLN_TEST_OK(mln_test_style_finish_text(&root, value, 128, NULL)); \
    TEST_ASSERT_EQUAL_STRING((expected), value);                      \
  } while (false)

static void root_properties_change_the_light_and_the_transition(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  EXPECT_ROOT_PROPERTY("", map, "light");
  // MapLibre gives a style without a transition its default duration.
  EXPECT_ROOT_PROPERTY("{\"duration\":300}", map, "transition");

  MLN_TEST_AWAIT_OK(mln_map_set_style_root_property(
    map, MLN_BUFFER_LITERAL("light"),
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{\"intensity\":0.5,\"anchor\":\"viewport\"}")),
    &completion.descriptor, NULL
  ));
  EXPECT_ROOT_PROPERTY(
    "{\"anchor\":\"viewport\",\"intensity\":0.5}", map, "light"
  );

  MLN_TEST_AWAIT_OK(mln_map_set_style_root_property(
    map, MLN_BUFFER_LITERAL("transition"),
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{\"delay\":50,\"duration\":300}")),
    &completion.descriptor, NULL
  ));
  EXPECT_ROOT_PROPERTY("{\"duration\":300,\"delay\":50}", map, "transition");

  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "style root property \"light\"",
    mln_map_set_style_root_property(
      map, MLN_BUFFER_LITERAL("light"), MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{\"anchor\":7}")),
      &completion.descriptor, NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "not valid JSON",
    mln_map_set_style_root_property(
      map, MLN_BUFFER_LITERAL("transition"), MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{")),
      &completion.descriptor, NULL
    )
  );
  EXPECT_ROOT_PROPERTY(
    "{\"anchor\":\"viewport\",\"intensity\":0.5}", map, "light"
  );

  MLN_TEST_AWAIT_OK(mln_map_set_style_root_property(
    map, MLN_BUFFER_LITERAL("light"), MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("null")),
    &completion.descriptor, NULL
  ));
  MLN_TEST_AWAIT_OK(mln_map_set_style_root_property(
    map, MLN_BUFFER_LITERAL("transition"), MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("null")),
    &completion.descriptor, NULL
  ));
  EXPECT_ROOT_PROPERTY("", map, "light");
  EXPECT_ROOT_PROPERTY("{\"duration\":300}", map, "transition");

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// The library reads the other root properties from the style as it loaded,
// and can't change the sprite or the font faces after.
static void other_root_properties_read_back_as_loaded_and_reject_changes(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(
    map, MLN_BUFFER_LITERAL(
           "{\"version\":8,\"name\":\"plain\",\"sources\":{},\"layers\":[],"
           "\"projection\":{\"type\":\"globe\"}}"
         )
  );
  EXPECT_ROOT_PROPERTY("8", map, "version");
  EXPECT_ROOT_PROPERTY("\"plain\"", map, "name");
  EXPECT_ROOT_PROPERTY("{\"type\":\"globe\"}", map, "projection");
  EXPECT_ROOT_PROPERTY("", map, "sky");

  static const struct {
    const char* name;
    const char* value;
  } unsupported[] = {
    {"sprite", "\"sprite\""},
    {"font-faces", "{}"},
  };
  for (size_t index = 0; index < sizeof(unsupported) / sizeof(unsupported[0]);
       index += 1) {
    const mln_buffer_view name = {
      .data = (const uint8_t*)unsupported[index].name,
      .size = strlen(unsupported[index].name),
    };
    const mln_buffer_view value = {
      .data = (const uint8_t*)unsupported[index].value,
      .size = strlen(unsupported[index].value),
    };
    MLN_TEST_EXPECT_COMMAND_FAILED(
      MLN_STATUS_UNSUPPORTED, unsupported[index].name,
      mln_map_set_style_root_property(
        map, name, MLN_TEST_JSON_VALUE(value), &completion.descriptor, NULL
      )
    );
  }
  EXPECT_ROOT_PROPERTY("{\"type\":\"globe\"}", map, "projection");

  static const char* const rejected[] = {"layers", "sources", "Light", "fog"};
  for (size_t index = 0; index < sizeof(rejected) / sizeof(rejected[0]);
       index += 1) {
    const mln_buffer_view name = {
      .data = (const uint8_t*)rejected[index],
      .size = strlen(rejected[index]),
    };
    MLN_TEST_EXPECT_COMMAND_FAILED(
      MLN_STATUS_INVALID_ARGUMENT, "not a style root property",
      mln_map_set_style_root_property(
        map, name, MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{}")), &completion.descriptor, NULL
      )
    );
    mln_test_completion root = mln_test_completion_buffer_view();
    MLN_TEST_OK(
      mln_map_get_style_root_property(map, name, &root.descriptor, NULL)
    );
    char value[8];
    TEST_ASSERT_EQUAL_INT(
      MLN_STATUS_INVALID_ARGUMENT,
      mln_test_style_finish_text(&root, value, sizeof(value), NULL)
    );
  }

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Sets a root property, and returns how the command completed. The library can
// refuse a property that it can't change while the style is loaded.
static mln_status set_root_property(
  mln_map map, const char* name, const char* value
) {
  mln_test_completion set = mln_test_completion_default(0);
  MLN_TEST_OK(mln_map_set_style_root_property(
    map, mln_buffer_view_from_cstr(name), MLN_TEST_JSON_VALUE(mln_buffer_view_from_cstr(value)),
    &set.descriptor, NULL
  ));
  const mln_status status = mln_test_completion_finish(&set);
  if (status == MLN_STATUS_UNSUPPORTED) {
    TEST_ASSERT_NOT_NULL_MESSAGE(
      strstr(mln_test_completion_diagnostic(&set), name),
      mln_test_completion_diagnostic(&set)
    );
  } else {
    TEST_ASSERT_EQUAL_INT_MESSAGE(
      MLN_STATUS_OK, status, mln_test_completion_diagnostic(&set)
    );
  }
  mln_test_completion_destroy(&set);
  return status;
}

// The terrain changes while the style is loaded, and reads back as set. A
// source that the style has must be a raster-dem source; one it lacks is fine.
static void the_terrain_changes_and_reads_back(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(map, mln_test_empty_style_json);
  MLN_TEST_AWAIT_OK(mln_map_add_style_source_json(
    map, MLN_BUFFER_LITERAL("dem"),
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{\"type\":\"raster-dem\",\"tiles\":[\"fixture://"
                       "dem/{z}/{x}/{y}.png\"]}")),
    &completion.descriptor, NULL
  ));
  MLN_TEST_AWAIT_OK(mln_map_add_style_source_json(
    map, MLN_BUFFER_LITERAL("points"),
    MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL(MLN_TEST_EMPTY_GEOJSON_SOURCE)), &completion.descriptor,
    NULL
  ));
  EXPECT_ROOT_PROPERTY("", map, "terrain");

  TEST_ASSERT_EQUAL_INT(
    MLN_STATUS_OK, set_root_property(map, "terrain", "{\"source\":\"dem\"}")
  );
  EXPECT_ROOT_PROPERTY("{\"source\":\"dem\",\"exaggeration\":1.0}", map, "terrain");
  TEST_ASSERT_EQUAL_INT(
    MLN_STATUS_OK,
    set_root_property(map, "terrain", "{\"source\":\"dem\",\"exaggeration\":2.5}")
  );
  EXPECT_ROOT_PROPERTY("{\"source\":\"dem\",\"exaggeration\":2.5}", map, "terrain");

  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "not a raster-dem source",
    mln_map_set_style_root_property(
      map, MLN_BUFFER_LITERAL("terrain"),
      MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{\"source\":\"points\"}")), &completion.descriptor,
      NULL
    )
  );
  MLN_TEST_EXPECT_COMMAND_FAILED(
    MLN_STATUS_INVALID_ARGUMENT, "style root property \"terrain\"",
    mln_map_set_style_root_property(
      map, MLN_BUFFER_LITERAL("terrain"),
      MLN_TEST_JSON_VALUE(MLN_BUFFER_LITERAL("{\"source\":\"dem\",\"exaggeration\":-1}")),
      &completion.descriptor, NULL
    )
  );
  EXPECT_ROOT_PROPERTY("{\"source\":\"dem\",\"exaggeration\":2.5}", map, "terrain");

  TEST_ASSERT_EQUAL_INT(
    MLN_STATUS_OK, set_root_property(map, "terrain", "{\"source\":\"later\"}")
  );
  TEST_ASSERT_EQUAL_INT(MLN_STATUS_OK, set_root_property(map, "terrain", "null"));
  EXPECT_ROOT_PROPERTY("", map, "terrain");

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// The projection and the sky change while the style is loaded, and read back
// as set, where the library can change them. Where it can't, they read back as
// the style loaded them.
static void the_projection_and_the_sky_change(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_test_load_style_and_wait(
    map, MLN_BUFFER_LITERAL(
           "{\"version\":8,\"sources\":{},\"layers\":[],"
           "\"projection\":{\"type\":\"globe\"}}"
         )
  );

  TEST_ASSERT_EQUAL_INT(
    MLN_STATUS_OK,
    set_root_property(map, "projection", "{\"type\":\"mercator\"}")
  );
  EXPECT_ROOT_PROPERTY("{\"type\":\"mercator\"}", map, "projection");
  TEST_ASSERT_EQUAL_INT(
    MLN_STATUS_OK, set_root_property(map, "projection", "null")
  );
  EXPECT_ROOT_PROPERTY("", map, "projection");

  TEST_ASSERT_EQUAL_INT(
    MLN_STATUS_OK,
    set_root_property(map, "sky", "{\"sky-color\":\"#ff0000\"}")
  );
  mln_test_completion root = mln_test_completion_buffer_view();
  MLN_TEST_OK(mln_map_get_style_root_property(
    map, MLN_BUFFER_LITERAL("sky"), &root.descriptor, NULL
  ));
  char value[128];
  MLN_TEST_OK(mln_test_style_finish_text(&root, value, sizeof(value), NULL));
  TEST_ASSERT_NOT_NULL_MESSAGE(strstr(value, "\"sky-color\""), value);
  TEST_ASSERT_EQUAL_INT(MLN_STATUS_OK, set_root_property(map, "sky", "null"));
  EXPECT_ROOT_PROPERTY("", map, "sky");

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(style_commands_copy_inputs_and_fail_on_duplicate_or_missing_ids);
  RUN_TEST(missing_style_ids_report_not_found);
  RUN_TEST(global_state_reads_back_defaults_and_set_properties);
  RUN_TEST(the_loaded_style_document_reads_back_as_loaded);
  RUN_TEST(root_properties_change_the_light_and_the_transition);
  RUN_TEST(other_root_properties_read_back_as_loaded_and_reject_changes);
  RUN_TEST(the_projection_and_the_sky_change);
  RUN_TEST(the_terrain_changes_and_reads_back);
}
