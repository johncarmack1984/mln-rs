#include "support/test_support.h"

static mln_screen_point pixel_for(
  mln_map map, const mln_map_view* view, mln_lat_lng coordinate
) {
  mln_projected_point projected = {0};
  MLN_TEST_OK(
    mln_map_pixels_for_lat_lngs(map, view, &coordinate, 1, &projected, NULL)
  );
  return projected.point;
}

static mln_lat_lng coordinate_for(
  mln_map map, const mln_map_view* view, mln_screen_point point
) {
  mln_lat_lng coordinate = {0};
  MLN_TEST_OK(
    mln_map_lat_lngs_for_pixels(map, view, &point, 1, true, &coordinate, NULL)
  );
  return coordinate;
}

static void conversions_agree_singly_and_in_batches_and_invert(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map_create_options options = mln_test_map_options();
  options.initial_extent.width = 200;
  options.initial_extent.height = 100;
  mln_map map = mln_test_create_map_with_options(runtime, &options);
  mln_camera_update update = {
    .size = sizeof(mln_camera_update),
    .camera = {.size = sizeof(mln_camera_options)}
  };
  update.camera.fields = MLN_CAMERA_OPTION_CENTER | MLN_CAMERA_OPTION_ZOOM;
  update.camera.center.latitude = 0.0;
  update.camera.center.longitude = 0.0;
  update.camera.zoom = 2.0;
  MLN_TEST_AWAIT_OK(
    mln_map_update_camera(map, &update, &completion.descriptor, NULL)
  );

  const mln_lat_lng coordinates[2] = {
    {.latitude = 0.0, .longitude = 0.0},
    {.latitude = 10.0, .longitude = 20.0},
  };
  const mln_screen_point center = pixel_for(map, NULL, coordinates[0]);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 100.0, center.x);
  TEST_ASSERT_DOUBLE_WITHIN(1e-6, 50.0, center.y);
  const mln_screen_point north_east = pixel_for(map, NULL, coordinates[1]);
  TEST_ASSERT_GREATER_THAN_DOUBLE(center.x, north_east.x);
  TEST_ASSERT_LESS_THAN_DOUBLE(center.y, north_east.y);

  mln_projected_point points[2] = {0};
  MLN_TEST_OK(
    mln_map_pixels_for_lat_lngs(map, NULL, coordinates, 2, points, NULL)
  );
  const mln_screen_point singles[2] = {center, north_east};
  for (size_t index = 0; index < 2; index += 1) {
    TEST_ASSERT_EQUAL_DOUBLE(singles[index].x, points[index].point.x);
    TEST_ASSERT_EQUAL_DOUBLE(singles[index].y, points[index].point.y);
    const mln_lat_lng back = coordinate_for(map, NULL, singles[index]);
    TEST_ASSERT_DOUBLE_WITHIN(1e-6, coordinates[index].latitude, back.latitude);
    TEST_ASSERT_DOUBLE_WITHIN(
      1e-6, coordinates[index].longitude, back.longitude
    );
  }

  mln_lat_lng round_trip[2] = {0};
  MLN_TEST_OK(
    mln_map_lat_lngs_for_pixels(map, NULL, singles, 2, true, round_trip, NULL)
  );
  for (size_t index = 0; index < 2; index += 1) {
    TEST_ASSERT_DOUBLE_WITHIN(
      1e-6, coordinates[index].latitude, round_trip[index].latitude
    );
    TEST_ASSERT_DOUBLE_WITHIN(
      1e-6, coordinates[index].longitude, round_trip[index].longitude
    );
  }

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

static void empty_batches_convert_to_empty_results(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);

  MLN_TEST_OK(mln_map_pixels_for_lat_lngs(map, NULL, NULL, 0, NULL, NULL));
  MLN_TEST_OK(
    mln_map_lat_lngs_for_pixels(map, NULL, NULL, 0, true, NULL, NULL)
  );
  MLN_TEST_OK(
    mln_map_lat_lngs_for_pixels(map, NULL, NULL, 0, false, NULL, NULL)
  );

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

// Explicit views keep the copy of the world that their center is given in.
static void explicit_view_keeps_its_centers_world_copy(void) {
  mln_runtime runtime = mln_test_create_runtime();
  mln_map map = mln_test_create_map(runtime);
  mln_map_snapshot snapshot = {.size = sizeof(mln_map_snapshot)};
  MLN_TEST_OK(mln_map_get_snapshot(map, &snapshot, NULL));

  mln_map_view shifted = snapshot.view;
  shifted.camera.center.latitude = 10.0;
  shifted.camera.center.longitude = 190.0;
  const mln_screen_point mid = {
    .x = shifted.extent.width / 2.0,
    .y = shifted.extent.height / 2.0,
  };
  mln_lat_lng unwrapped = {0};
  MLN_TEST_OK(mln_map_lat_lngs_for_pixels(
    map, &shifted, &mid, 1, false, &unwrapped, NULL
  ));
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 10.0, unwrapped.latitude);
  TEST_ASSERT_DOUBLE_WITHIN(1e-9, 190.0, unwrapped.longitude);

  mln_test_destroy_map(map);
  mln_test_destroy_runtime(runtime);
}

MLN_TEST_GROUP {
  RUN_TEST(conversions_agree_singly_and_in_batches_and_invert);
  RUN_TEST(empty_batches_convert_to_empty_results);
  RUN_TEST(explicit_view_keeps_its_centers_world_copy);
}
