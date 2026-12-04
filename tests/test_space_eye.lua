--
-- linspace endpoint/retstep and eye shape/offset options.
--

local numlua = require("numlua")

test("linspace supports endpoint=false", function()
  assert_tensor(numlua.linspace(0, 1, 4, { endpoint = false }),
    { 0, 0.25, 0.5, 0.75 })
  assert_error(function() numlua.linspace(0, 1, 4, { endpoint = 1 }) end,
    "endpoint")
end)

test("linspace retstep returns the spacing", function()
  local values, step = numlua.linspace(0, 1, 4, { retstep = true })
  assert_tensor(values, { 0, 1 / 3, 2 / 3, 1 }, 1e-6)
  assert_near(step, 1 / 3, 1e-12)
end)

test("eye supports rectangular shapes", function()
  assert_shape(numlua.eye(3, 4), { 3, 4 })
  assert_tensor(numlua.eye(2, 3), { { 1, 0, 0 }, { 0, 1, 0 } })
  assert_error(function() numlua.eye(-1) end, "non-negative")
end)

test("eye supports diagonal offsets", function()
  assert_tensor(numlua.eye(3, 4, { k = 1 }),
    { { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 } })
  assert_tensor(numlua.eye(3, { k = -1 }),
    { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } })
end)

test("eye/identity validate order", function()
  assert_shape(numlua.identity(2, { order = "C" }), { 2, 2 })
  assert_error(function() numlua.eye(2, { order = "F" }) end, "order")
end)
