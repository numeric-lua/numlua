--
-- numlua.lib.array_utils normalization/byte_bounds and memory-sharing checks.
--

local numlua = require("numlua")
local utils = numlua.lib.array_utils

test("array_utils.normalize_axis_index uses 1-based axes", function()
  assert_eq(utils.normalize_axis_index(1, 3), 1)
  assert_eq(utils.normalize_axis_index(-1, 3), 3)
  assert_eq(utils.normalize_axis_index(-3, 3), 1)
  assert_error(function() utils.normalize_axis_index(0, 3) end,
    "non-zero integer")
  assert_error(function() utils.normalize_axis_index(4, 3) end,
    "out of bounds")
  assert_error(function() utils.normalize_axis_index(1, -1) end,
    "non-negative integer")
end)

test("array_utils.normalize_axis_tuple handles tables and duplicates", function()
  assert_near(utils.normalize_axis_tuple({ 1, -1 }, 3), { 1, 3 })
  assert_near(utils.normalize_axis_tuple(2, 3), { 2 })
  assert_eq(#utils.normalize_axis_tuple({}, 3), 0)
  assert_error(function() utils.normalize_axis_tuple({ 1, 1 }, 3) end,
    "repeated axis")
  local repeated = utils.normalize_axis_tuple({ 1, 1 }, 3, "axis", true)
  assert_near(repeated, { 1, 1 })
  assert_error(function() utils.normalize_axis_tuple({ 1 }, 3, "a", 1) end,
    "boolean")
end)

test("array_utils.byte_bounds reports byte ranges", function()
  local t = numlua.array({ 1, 2, 3, 4, 5, 6 }, { dtype = "float64" })
  local low, high = utils.byte_bounds(t)
  assert_eq(high - low, 48)
  local view = t:narrow(1, 3, 2)
  local view_low, view_high = utils.byte_bounds(view)
  assert_eq(view_high - view_low, 16)
  assert_eq(view_low - low, 16)
  assert_eq(numlua.shares_memory(t, view), true)
  assert_eq(numlua.may_share_memory(t, view), true)
end)

test("shares_memory/may_share_memory detect copies and disjoint views", function()
  local t = numlua.array({ 1, 2, 3, 4, 5, 6 }, { dtype = "float64" })
  local copy = t:clone()
  assert_eq(numlua.shares_memory(t, copy), false)
  assert_eq(numlua.may_share_memory(t, copy), false)
  local left = t:narrow(1, 1, 2)
  local right = t:narrow(1, 5, 2)
  assert_eq(numlua.shares_memory(left, right), false)
  assert_eq(numlua.may_share_memory(left, right), false)
  local middle = t:narrow(1, 2, 3)
  assert_eq(numlua.shares_memory(left, middle), true)
  assert_eq(numlua.shares_memory(numlua.zeros(0), t), false)
end)
