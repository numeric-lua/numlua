--
-- Array-like rtol/atol in isclose.
--

local numlua = require("numlua")

test("isclose accepts a per-element rtol table", function()
  local a = numlua.array({ 1.0, 2.0, 3.0 })
  local b = numlua.array({ 1.1, 2.1, 3.1 })
  local close = numlua.isclose(a, b, { 0.2, 0.01, 0.2 }, 0)
  assert_tensor(close, { true, false, true })
end)

test("isclose accepts an atol tensor", function()
  local a = numlua.array({ 1.0, 2.0 })
  local b = numlua.array({ 1.1, 2.1 })
  local close = numlua.isclose(a, b, 0,
    numlua.array({ 0.2, 0.05 }, { dtype = "float64" }))
  assert_tensor(close, { true, false })
end)

test("isclose broadcasts rtol and atol together", function()
  local a = numlua.array({ { 1.0 }, { 2.0 } })
  local b = numlua.array({ { 1.1, 2.1 }, { 2.1, 4.1 } })
  local close = numlua.isclose(a, b, { { 0.2 }, { 0.01 } }, 0)
  assert_tensor(close, { { true, false }, { false, false } })
end)

test("isclose validates tensor tolerances", function()
  assert_error(function()
    numlua.isclose(numlua.zeros(2), numlua.zeros(2),
      { -0.1, 0.1 })
  end, "rtol")
  assert_error(function()
    numlua.isclose(numlua.zeros(2), numlua.zeros(2), 0,
      { 0 / 0, 0.1 })
  end, "atol")
end)

test("scalar tolerances still work", function()
  assert_tensor(numlua.isclose(numlua.array({ 1.0 }), numlua.array({ 1.1 }),
    0.2, 0), { true })
  assert_eq(numlua.allclose(numlua.array({ 1.0 }), numlua.array({ 1.1 }),
    0.2, 0), true)
end)
