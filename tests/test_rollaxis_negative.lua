--
-- Negative rollaxis destinations.
--

local numlua = require("numlua")

local values = numlua.arange(1, 9):reshape(2, 2, 2)

test("rollaxis accepts start=-1", function()
  assert_shape(numlua.rollaxis(values, 1, -1), { 2, 2, 2 })
  assert_eq(numlua.rollaxis(values, 1, -1):get(1, 1, 1), 1)
end)

test("rollaxis accepts start=-2", function()
  local moved = numlua.rollaxis(values, 1, -2)
  assert_shape(moved, { 2, 2, 2 })
  assert_eq(moved:get(1, 1, 1), 1)
end)

test("rollaxis start=-3 equals start=1", function()
  assert_true(numlua.rollaxis(values, 2, -3):equal(
    numlua.rollaxis(values, 2, 1)))
end)

test("rollaxis default still moves to the front", function()
  assert_true(numlua.rollaxis(values, 2):equal(
    numlua.rollaxis(values, 2, 1)))
end)

test("rollaxis validates negative destinations", function()
  assert_error(function() numlua.rollaxis(values, 1, -4) end, "start")
  assert_error(function() numlua.rollaxis(values, 1, 0) end, "start")
end)
