// A map over terrain: its projections meet the ground that it drew and read
// its heights, its center stands on that ground while the viewport clamps it,
// and its creation takes the terrain's options.

#include <math.h>
#include <string.h>

#include "support/map.h"
#include "support/resources.h"
#include "support/test_support.h"

// A 4x4 DEM tile of ground 1000 m high everywhere, in the Mapbox encoding:
// (1 * 65536 + 173 * 256 + 176) * 0.1 - 10000.
static const uint8_t level_dem_png[] = {
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
  0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04,
  0x08, 0x06, 0x00, 0x00, 0x00, 0xa9, 0xf1, 0x9e, 0x7e, 0x00, 0x00, 0x00,
  0x12, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x5c, 0xbb, 0xe1,
  0x3f, 0x32, 0x66, 0x20, 0x5d, 0x00, 0x00, 0xee, 0x38, 0x25, 0xd1, 0x5b,
  0xe2, 0x5b, 0x2d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
  0x42, 0x60, 0x82,
};

static const mln_test_provided_resource level_dem[] = {
  {.url = "test://dem/0/0/0.png",
   .response =
     {
       .status = MLN_RESOURCE_RESPONSE_STATUS_OK,
       .bytes = level_dem_png,
       .byte_count = sizeof(level_dem_png),
     }},
};

static const char level_terrain_style[] =
  "{\"version\":8,\"center\":[20,10],\"zoom\":11,\"pitch\":60,"
  "\"terrain\":{\"source\":\"dem\"},"
  "\"sources\":{\"dem\":{\"type\":\"raster-dem\","
  "\"tiles\":[\"test://dem/{z}/{x}/{y}.png\"],\"maxzoom\":0}},"
  "\"layers\":[{\"id\":\"background\",\"type\":\"background\"}]}";

static mln_view_location_info elevation_at(
  mln_map map, const mln_map_view* view, double latitude, double longitude
) {
  const mln_lat_lng coordinate = {
    .latitude = latitude, .longitude = longitude
  };
  mln_view_location_info result = {.size = sizeof(mln_view_location_info)};
  MLN_TEST_OK(mln_map_get_location_info(
    map, view, &coordinate, MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION, &result,
    NULL
  ));
  return result;
}

static bool has_elevation(mln_view_location_info info) {
  return (info.fields & MLN_VIEW_LOCATION_INFO_TERRAIN_ELEVATION) != 0;
}

static mln_map_snapshot read_snapshot(mln_map map) {
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));
  return snapshot;
}

// A static map over the level terrain, with its center clamped to the ground
// or not, and the terrain options its creation takes.
static mln_map create_terrain_map(mln_runtime runtime, bool clamped) {
  mln_map_create_options options = mln_test_map_options();
  options.initial_extent =
    (mln_logical_extent){.width = 64, .height = 64, .scale_factor = 1.0};
  options.map_mode = MLN_MAP_MODE_STATIC;
  options.fields |= MLN_MAP_CREATE_OPTION_TERRAIN_SKIRT_LENGTH |
                    MLN_MAP_CREATE_OPTION_TERRAIN_DRAPE_MEMORY_LIMIT;
  options.terrain_skirt_length = MLN_TERRAIN_SKIRT_LENGTH_NONE;
  options.terrain_drape_memory_limit = UINT64_C(16) << 20;
  mln_map map = mln_test_create_map_with_options(runtime, &options);
  const mln_map_options viewport = {
    .size = sizeof(mln_map_options),
    .fields = MLN_MAP_OPTION_CENTER_CLAMPED_TO_GROUND,
    .center_clamped_to_ground = clamped,
  };
  MLN_TEST_AWAIT_OK(
    mln_map_set_options(map, &viewport, &completion.descriptor, NULL)
  );
  TEST_ASSERT_EQUAL(
    clamped, read_snapshot(map).view.viewport.center_clamped_to_ground
  );
  mln_test_load_style_and_wait(map, MLN_BUFFER_LITERAL(level_terrain_style));
  return map;
}

// The map's center stays at sea level, under ground 1000 m high, so a point
// below the center meets the ground nearer the camera than sea level, as a
// projection made before the ground drew converts it, and converts back to
// itself on the ground. A projection of a view given to it converts on the
// same ground, and the map's own conversions meet the ground once it draws.
static void a_maps_projection_meets_and_reads_the_drawn_ground(void) {
  mln_test_provider* provider = mln_test_provider_create(level_dem, 1);
  mln_runtime runtime = mln_test_create_runtime();
  mln_test_provider_install(runtime, provider);
  mln_map map = create_terrain_map(runtime, false);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_offscreen(map, &fixture));

  // A static map draws nothing until a still image asks, so there's no
  // ground to read yet, and conversions happen on the flat map.
  TEST_ASSERT_FALSE(has_elevation(elevation_at(map, NULL, 10.0, 20.0)));
  const mln_screen_point below = {.x = 32.0, .y = 56.0};
  mln_lat_lng at_sea_level = {0};
  MLN_TEST_OK(mln_map_lat_lngs_for_pixels(
    map, NULL, &below, 1, true, &at_sea_level, NULL
  ));

  MLN_TEST_OK(mln_test_render_still_image(&fixture, map));
  const mln_map_snapshot snapshot = read_snapshot(map);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 0.0, snapshot.view.camera.center_altitude);
  const mln_view_location_info center = elevation_at(map, NULL, 10.0, 20.0);
  TEST_ASSERT_TRUE(has_elevation(center));
  TEST_ASSERT_DOUBLE_WITHIN(0.1, 1000.0, center.elevation_meters);
  TEST_ASSERT_FALSE(has_elevation(elevation_at(map, NULL, -60.0, -100.0)));

  mln_lat_lng on_ground = {0};
  MLN_TEST_OK(mln_map_lat_lngs_for_pixels(
    map, NULL, &below, 1, true, &on_ground, NULL
  ));
  TEST_ASSERT_TRUE(at_sea_level.latitude - on_ground.latitude > 1e-3);
  mln_projected_point back = {0};
  MLN_TEST_OK(
    mln_map_pixels_for_lat_lngs(map, NULL, &on_ground, 1, &back, NULL)
  );
  TEST_ASSERT_DOUBLE_WITHIN(0.01, below.x, back.point.x);
  TEST_ASSERT_DOUBLE_WITHIN(0.01, below.y, back.point.y);

  mln_lat_lng from_view = {0};
  MLN_TEST_OK(mln_map_lat_lngs_for_pixels(
    map, &snapshot.view, &below, 1, true, &from_view, NULL
  ));
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, on_ground.latitude, from_view.latitude);
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, on_ground.longitude, from_view.longitude);
  TEST_ASSERT_DOUBLE_WITHIN(
    0.1, 1000.0, elevation_at(map, &snapshot.view, 10.0, 20.0).elevation_meters
  );

  // A view in another coordinate system does not attach the map's Mercator
  // terrain.
  mln_map_view identity_view = snapshot.view;
  memset(identity_view.projection.from, 0, MLN_PROJECTION_NAME_CAPACITY);
  memset(identity_view.projection.to, 0, MLN_PROJECTION_NAME_CAPACITY);
  memcpy(identity_view.projection.from, "identity", sizeof("identity"));
  memcpy(identity_view.projection.to, "identity", sizeof("identity"));
  TEST_ASSERT_FALSE(
    has_elevation(elevation_at(map, &identity_view, 10.0, 20.0))
  );

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
  mln_test_provider_destroy(provider);
}

// With the clamp on, the center stands on the ground once it draws.
static void a_clamped_center_stands_on_the_drawn_ground(void) {
  mln_test_provider* provider = mln_test_provider_create(level_dem, 1);
  mln_runtime runtime = mln_test_create_runtime();
  mln_test_provider_install(runtime, provider);
  mln_map map = create_terrain_map(runtime, true);
  mln_test_render_fixture fixture = {0};
  TEST_ASSERT_TRUE(mln_test_render_fixture_create_offscreen(map, &fixture));

  MLN_TEST_OK(mln_test_render_still_image(&fixture, map));
  TEST_ASSERT_DOUBLE_WITHIN(
    0.1, 1000.0, read_snapshot(map).view.camera.center_altitude
  );

  mln_test_render_fixture_destroy(&fixture);
  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
  mln_test_provider_destroy(provider);
}

static void a_map_rejects_an_unknown_terrain_skirt_length(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map_create_options options = mln_test_map_options();
  options.fields |= MLN_MAP_CREATE_OPTION_TERRAIN_SKIRT_LENGTH;
  options.terrain_skirt_length = 9;
  mln_map map = MLN_HANDLE_NULL;
  TEST_ASSERT_EQUAL_INT(
    MLN_STATUS_INVALID_ARGUMENT,
    mln_test_map_create_status(runtime, &options, &map)
  );
  TEST_ASSERT_EQUAL_UINT64(MLN_HANDLE_NULL, map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(a_maps_projection_meets_and_reads_the_drawn_ground);
  RUN_TEST(a_clamped_center_stands_on_the_drawn_ground);
  RUN_TEST(a_map_rejects_an_unknown_terrain_skirt_length);
}
