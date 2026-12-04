--
-- N-D sliding_window_view.
--

local numlua = require("numlua")

test("sliding_window_view windows the last axis", function()
  local values = numlua.array({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } },
    { dtype = "int64" })
  local windows = numlua.sliding_window_view(values, 2)
  assert_shape(windows, { 2, 3, 2 })
  assert_eq(windows:get(1, 3, 1), 3)
  assert_eq(windows:get(2, 1, 2), 6)
end)

test("sliding_window_view supports an explicit axis", function()
  local values = numlua.array({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } },
    { dtype = "int64" })
  local windows = numlua.sliding_window_view(values, 2, 1)
  assert_shape(windows, { 1, 4, 2 })
  assert_eq(windows:get(1, 1, 1), 1)
  assert_eq(windows:get(1, 1, 2), 5)
end)

test("sliding_window_view supports tuple windows", function()
  local values = numlua.array({
    { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 },
  }, { dtype = "int64" })
  local windows = numlua.sliding_window_view(values, { 2, 2 })
  assert_shape(windows, { 2, 2, 2, 2 })
  assert_eq(windows:get(1, 1, 1, 1), 1)
  assert_eq(windows:get(1, 1, 2, 2), 5)
  assert_eq(windows:get(2, 2, 1, 1), 5)
end)

test("sliding_window_view supports negative axes", function()
  local values = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  local windows = numlua.sliding_window_view(values, 2, -1)
  assert_shape(windows, { 2, 2, 2 })
end)

test("sliding_window_view validates windows and axes", function()
  local values = numlua.zeros(2, 3)
  assert_error(function() numlua.sliding_window_view(values, 4) end,
    "exceeds")
  assert_error(function()
    numlua.sliding_window_view(values, { 2, 2 }, { 1, 1 })
  end, "unique")
  assert_error(function()
    numlua.sliding_window_view(values, { 2, 2 }, 1)
  end, "lengths")
end)
