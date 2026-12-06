--
-- interp period wrapping.
--

local numlua = require("numlua")

local xp = numlua.array({ 0, 1 }, { dtype = "float64" })
local fp = numlua.array({ 0, 10 }, { dtype = "float64" })

test("interp period wraps values above the range", function()
  local value = numlua.interp(2.5, xp, fp, nil, nil, 2)
  assert_shape(value, {})
  assert_near(value:item(), 5, 1e-9)
end)

test("interp period wraps values below the range", function()
  local value = numlua.interp(-1.5, xp, fp, nil, nil, 2)
  assert_near(value:item(), 5, 1e-9)
end)

test("interp period supports scalar and table x", function()
  assert_near(numlua.interp(0.5, xp, fp, nil, nil, 2):item(), 5, 1e-9)
  assert_tensor(numlua.interp({ 0.5, 2.5 }, xp, fp, nil, nil, 2),
    { 5, 5 }, 1e-9)
end)

test("interp period ignores left/right outside values", function()
  local value = numlua.interp(4.5, xp, fp, -1, 99, 2)
  assert_near(value:item(), 5, 1e-9)
end)

test("interp validates period", function()
  assert_error(function() numlua.interp(0, xp, fp, nil, nil, 0) end,
    "period")
  assert_error(function() numlua.interp(0, xp, fp, nil, nil, 0.5) end,
    "span")
end)
