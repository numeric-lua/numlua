--
-- Axis-table support for max/min/any/all/count_nonzero.
--

local numlua = require("numlua")

test("max supports axis tables", function()
  local t = numlua.array({ { 1, 5, 2 }, { 4, 2, 6 } },
    { dtype = "float64" })
  assert_near(numlua.max(t, { 2 }):totable(), { 5, 6 }, 1e-9)
  assert_near(numlua.max(t, { 1, 2 }):item(), 6, 1e-9)
  local keep = numlua.max(t, { 1, 2 }, true)
  assert_near(keep:sizes(), { 1, 1 })
  assert_near(keep:item(), 6, 1e-9)
  assert_error(function() numlua.max(t, { 1, 1 }) end, "repeated axis")
  assert_error(function() numlua.max(t, {}) end, "empty")
end)

test("min supports axis tables", function()
  local t = numlua.array({ { 1, 5, 2 }, { 4, 2, 6 } },
    { dtype = "float64" })
  assert_near(numlua.min(t, { 1 }):totable(), { 1, 2, 2 }, 1e-9)
  assert_near(numlua.min(t, { 1, 2 }):item(), 1, 1e-9)
  local keep = numlua.min(t, { 1 }, true)
  assert_near(keep:sizes(), { 1, 3 })
  assert_error(function() numlua.min(t, { 3 }) end, "out of bounds")
end)

test("any supports axis tables", function()
  local t = numlua.array({ { false, false, true },
    { false, false, false } })
  assert_tensor(numlua.any(t, { 2 }), { true, false })
  assert_eq(numlua.any(t, { 1, 2 }):item(), true)
  local keep = numlua.any(t, { 1 }, true)
  assert_near(keep:sizes(), { 1, 3 })
  assert_tensor(keep, { { false, false, true } })
  assert_error(function() numlua.any(t, { 1, 1 }) end, "repeated axis")
end)

test("all supports axis tables", function()
  local t = numlua.array({ { true, true, true },
    { true, false, true } })
  assert_tensor(numlua.all(t, { 2 }), { true, false })
  assert_eq(numlua.all(t, { 1, 2 }):item(), false)
  local keep = numlua.all(t, { 2 }, true)
  assert_near(keep:sizes(), { 2, 1 })
  assert_tensor(keep, { { true }, { false } })
  assert_error(function() numlua.all(t, {}) end, "empty")
end)

test("count_nonzero supports axis tables", function()
  local t = numlua.array({ { 1, 0, 2 }, { 0, 3, 0 } },
    { dtype = "int64" })
  local counts = numlua.count_nonzero(t, { 2 })
  assert_eq(counts:dtype(), "int64")
  assert_tensor(counts, { 2, 1 })
  assert_eq(numlua.count_nonzero(t, { 1, 2 }):item(), 3)
  local keep = numlua.count_nonzero(t, { 1 }, true)
  assert_near(keep:sizes(), { 1, 3 })
  assert_tensor(keep, { { 1, 1, 1 } })
  assert_error(function() numlua.count_nonzero(t, { 4 }) end,
    "out of bounds")
end)
