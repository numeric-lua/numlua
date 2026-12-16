--
-- conjugate/fabs/true_divide and real_if_close/asfarray.
--

local numlua = require("numlua")

test("conjugate aliases conj with tables", function()
  assert_tensor(numlua.conjugate({ 1, 2 }), { 1, 2 })
end)

test("fabs aliases abs with tables", function()
  assert_tensor(numlua.fabs({ -1, 2 }), { 1, 2 })
end)

test("true_divide aliases divide with tables", function()
  assert_near(numlua.true_divide({ 4, 9 }, { 2, 3 }):totable(),
    { 2, 3 }, 1e-6)
end)

test("real_if_close accepts tables", function()
  assert_tensor(numlua.real_if_close({ 1, 2 }), { 1, 2 })
  assert_tensor(numlua.real_if_close({ 1, 2 }, 1e-6), { 1, 2 })
end)

test("asfarray produces float64", function()
  local result = numlua.asfarray({ 1, 2 })
  assert_dtype(result, "float64")
  assert_tensor(result, { 1, 2 })
end)
