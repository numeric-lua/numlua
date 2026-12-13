--
-- Array-like inputs for apply/histogram/trim/column_stack helpers.
--

local numlua = require("numlua")

test("apply_along_axis accepts a table", function()
  local result = numlua.apply_along_axis(function(row)
    return numlua.sum(row)
  end, 2, { { 1, 2 }, { 3, 4 } })
  assert_tensor(result, { 3, 7 })
end)

test("apply_over_axes accepts a table", function()
  local result = numlua.apply_over_axes(function(value)
    return numlua.sum(value, 3, true)
  end, { { { 1, 2 }, { 3, 4 } } }, { 3 })
  assert_shape(result, { 1, 2, 1 })
end)

test("histogram_bin_edges accepts a table", function()
  assert_shape(numlua.histogram_bin_edges({ 1, 2, 3 }, { bins = 2 }), { 3 })
end)

test("trim_zeros accepts a table", function()
  assert_tensor(numlua.trim_zeros({ 0, 1, 2, 0 }), { 1, 2 })
end)

test("column_stack accepts tables", function()
  assert_tensor(numlua.column_stack({ { 1, 2 }, { 3, 4 } }),
    { { 1, 3 }, { 2, 4 } })
end)
