--
-- Axis-table support for nansum/nanprod/nanmean/median/nanmedian.
--

local numlua = require("numlua")

test("nansum supports axis tables", function()
  local t = numlua.array({ { 1, 0 / 0 }, { 3, 4 } },
    { dtype = "float64" })
  assert_near(numlua.nansum(t, { 1, 2 }):item(), 8, 1e-9)
  assert_near(numlua.nansum(t, { 2 }):totable(), { 1, 7 }, 1e-9)
  local keep = numlua.nansum(t, { 1 }, true)
  assert_near(keep:sizes(), { 1, 2 })
  local ints = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "int64" })
  assert_eq(numlua.nansum(ints, { 1, 2 }):dtype(), "int64")
  assert_error(function() numlua.nansum(t, { 1, 1 }) end, "repeated axis")
end)

test("nanprod supports axis tables", function()
  local t = numlua.array({ { 1, 0 / 0 }, { 3, 4 } },
    { dtype = "float64" })
  assert_near(numlua.nanprod(t, { 1, 2 }):item(), 12, 1e-9)
  assert_near(numlua.nanprod(t, { 2 }):totable(), { 1, 12 }, 1e-9)
  assert_near(numlua.nanprod({ { 0 / 0, 0 / 0 } }, { 1, 2 }):item(), 1,
    1e-9)
  local ints = numlua.array({ { 2, 3 }, { 4, 5 } }, { dtype = "int64" })
  assert_near(numlua.nanprod(ints, { 1, 2 }):item(), 120, 1e-9)
  assert_error(function() numlua.nanprod(t, {}) end, "empty")
end)

test("nanmean supports axis tables", function()
  local t = numlua.array({ { 1, 0 / 0, 3 }, { 4, 5, 6 } },
    { dtype = "float64" })
  assert_near(numlua.nanmean(t, { 1, 2 }):item(), 3.8, 1e-9)
  assert_near(numlua.nanmean(t, { 1 }):totable(), { 2.5, 5, 4.5 }, 1e-9)
  local keep = numlua.nanmean(t, { 1, 2 }, true)
  assert_near(keep:sizes(), { 1, 1 })
  assert_near(keep:item(), 3.8, 1e-9)
  local all_nan = numlua.nanmean({ { 0 / 0, 0 / 0 } }, { 1, 2 })
  assert_true(all_nan:item() ~= all_nan:item())
  assert_error(function() numlua.nanmean(t, { 4 }) end, "out of bounds")
end)

test("median supports axis tables", function()
  local t = numlua.array({ { 1, 2, 9 }, { 4, 5, 6 } },
    { dtype = "float64" })
  assert_near(numlua.median(t, { 1, 2 }):item(), 4.5, 1e-9)
  assert_near(numlua.median(t, { 2 }):totable(), { 2, 5 }, 1e-9)
  local keep = numlua.median(t, { 1, 2 }, true)
  assert_near(keep:sizes(), { 1, 1 })
  assert_near(keep:item(), 4.5, 1e-9)
  local t3 = numlua.arange(24, { dtype = "float64" }):reshape({ 2, 3, 4 })
  local m = numlua.median(t3, { 1, 3 })
  assert_near(m:sizes(), { 3 })
  assert_near(m:totable(), { 7.5, 11.5, 15.5 }, 1e-9)
  assert_error(function() numlua.median(t, { 2, 2 }) end, "repeated axis")
end)

test("nanmedian supports axis tables", function()
  local t = numlua.array({ { 1, 0 / 0, 9 }, { 4, 5, 6 } },
    { dtype = "float64" })
  assert_near(numlua.nanmedian(t, { 1, 2 }):item(), 5, 1e-9)
  assert_near(numlua.nanmedian(t, { 2 }):totable(), { 5, 5 }, 1e-9)
  assert_near(numlua.nanmedian(t, { 1 }):totable(), { 2.5, 5, 7.5 }, 1e-9)
  local keep = numlua.nanmedian(t, { 1, 2 }, true)
  assert_near(keep:sizes(), { 1, 1 })
  assert_near(keep:item(), 5, 1e-9)
  local all_nan = numlua.nanmedian({ { 0 / 0, 0 / 0 } }, { 1, 2 })
  assert_true(all_nan:item() ~= all_nan:item())
  local t3 = numlua.array({ { { 1, 0 / 0 }, { 3, 4 } },
    { { 5, 6 }, { 0 / 0, 8 } } }, { dtype = "float64" })
  local m = numlua.nanmedian(t3, { 1, 3 })
  assert_near(m:sizes(), { 2 })
  assert_near(m:totable(), { 5, 4 }, 1e-9)
  assert_error(function() numlua.nanmedian(t, {}) end, "empty")
end)
