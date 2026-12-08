--
-- Array-like indices for take_along_axis/put_along_axis.
--

local numlua = require("numlua")

local values = numlua.array({ { 10, 30, 20 }, { 60, 40, 50 } },
  { dtype = "int64" })

test("take_along_axis accepts a flat table", function()
  assert_tensor(numlua.take_along_axis(values, { 2, 1 }), { 30, 10 })
end)

test("take_along_axis accepts a table along an axis", function()
  assert_tensor(numlua.take_along_axis(values, { { 2, 1, 3 } }, 2),
    { { 30, 10, 20 }, { 40, 60, 50 } })
end)

test("take_along_axis preserves a 2-D table shape", function()
  assert_tensor(numlua.take_along_axis(values,
    { { 1, 2 }, { 2, 1 } }, 2), { { 10, 30 }, { 40, 60 } })
end)

test("put_along_axis accepts table indices", function()
  local target = numlua.zeros(2, 3, { dtype = "int64" })
  numlua.put_along_axis(target, { { 1, 2, 3 }, { 3, 2, 1 } },
    { { 7, 8, 9 }, { 4, 5, 6 } }, 2)
  assert_tensor(target, { { 7, 8, 9 }, { 6, 5, 4 } })
end)

test("along-axis helpers reject fractional/boolean table indices", function()
  assert_error(function()
    numlua.take_along_axis(values, { { 1.5 } }, 2)
  end, "integers")
  assert_error(function()
    numlua.put_along_axis(numlua.zeros(2, 2), { { true } },
      numlua.zeros(1, 2), 2)
  end, "numeric")
end)
