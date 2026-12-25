--
-- Axis-table support for quantile/percentile/nanquantile/nanpercentile/average.
--

local numlua = require("numlua")

test("quantile supports axis tables and q tables", function()
  local t = numlua.arange(24, { dtype = "float64" }):reshape({ 2, 3, 4 })
  local med = numlua.quantile(t, 0.5, { 1, 3 })
  assert_near(med:sizes(), { 3 })
  assert_near(med:totable(), { 7.5, 11.5, 15.5 }, 1e-9)
  local q25 = numlua.quantile(t, 0.25, { 1, 3 })
  assert_near(q25:totable(), { 1.75, 5.75, 9.75 }, 1e-9)
  local both = numlua.quantile(t, { 0.25, 0.5 }, { 1, 3 })
  assert_near(both:sizes(), { 2, 3 })
  local keep = numlua.quantile(t, { 0.25, 0.5 }, { 1, 3 }, true)
  assert_near(keep:sizes(), { 2, 1, 3, 1 })
  assert_error(function()
    numlua.quantile(t, 0.5, { 1, 1 })
  end, "repeated axis")
end)

test("percentile supports axis tables", function()
  local t = numlua.arange(24, { dtype = "float64" }):reshape({ 2, 3, 4 })
  assert_near(numlua.percentile(t, 50, { 1, 3 }):totable(),
    { 7.5, 11.5, 15.5 }, 1e-9)
  assert_near(numlua.percentile(t, 25, { 1, 3 }):totable(),
    { 1.75, 5.75, 9.75 }, 1e-9)
  local keep = numlua.percentile(t, 50, { 1, 3 }, true)
  assert_near(keep:sizes(), { 1, 3, 1 })
end)

test("nanquantile supports axis tables", function()
  local t = numlua.array({ { { 1, 0 / 0 }, { 3, 4 } },
    { { 5, 6 }, { 0 / 0, 8 } } }, { dtype = "float64" })
  local med = numlua.nanquantile(t, 0.5, { 1, 3 })
  assert_near(med:sizes(), { 2 })
  assert_near(med:totable(), { 5, 4 }, 1e-9)
  local qs = numlua.nanquantile(t, { 0.25, 0.75 }, { 1, 3 })
  assert_near(qs:sizes(), { 2, 2 })
  assert_near(qs:get(1, 1), 3, 1e-9)
  assert_near(qs:get(2, 1), 5.5, 1e-9)
  local all_nan = numlua.nanquantile(
    numlua.array({ { { 0 / 0 } }, { { 0 / 0 } } }, { dtype = "float64" }),
    0.5, { 1, 3 })
  assert_true(all_nan:item() ~= all_nan:item())
  assert_error(function() numlua.nanquantile(t, 0.5, { 4 }) end,
    "out of bounds")
end)

test("nanpercentile supports axis tables", function()
  local t = numlua.array({ { { 1, 0 / 0 }, { 3, 4 } },
    { { 5, 6 }, { 0 / 0, 8 } } }, { dtype = "float64" })
  local med = numlua.nanpercentile(t, 50, { 1, 3 })
  assert_near(med:totable(), { 5, 4 }, 1e-9)
  local q25 = numlua.nanpercentile(t, 25, { 1, 3 })
  assert_near(q25:totable(), { 3, 3.5 }, 1e-9)
  local keep = numlua.nanpercentile(t, 50, { 1, 3 }, true)
  assert_near(keep:sizes(), { 1, 2, 1 })
end)

test("average supports axis tables", function()
  local t = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "float64" })
  assert_near(numlua.average(t, { 1, 2 }):item(), 3.5, 1e-9)
  local value = numlua.average(t, { 2 })
  assert_near(value:totable(), { 2, 5 }, 1e-9)
  local value2, count = numlua.average(t, { 1, 2 }, nil, true)
  assert_near(value2:item(), 3.5, 1e-9)
  assert_near(count:item(), 6, 1e-9)
  local weights = { { 1, 1, 1 }, { 1, 1, 0 } }
  local weighted, denominator = numlua.average(t, { 1, 2 }, weights, true)
  assert_near(weighted:item(), 3, 1e-9)
  assert_near(denominator:item(), 5, 1e-9)
  assert_error(function()
    numlua.average(t, { 1, 2 }, { 1, 2, 3 })
  end, "match the input shape")
  assert_error(function()
    numlua.average(t, { 1, 2 }, { { 0, 0, 0 }, { 0, 0, 0 } })
  end, "must not be zero")
end)
