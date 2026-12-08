--
-- take accepts Lua table/scalar indices.
--

local numlua = require("numlua")

local values = numlua.array({ 10, 20, 30 }, { dtype = "int64" })

test("take accepts table indices for flat input", function()
  assert_tensor(numlua.take(values, { 1, 3 }), { 10, 30 })
end)

test("take accepts table indices along an axis", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  assert_tensor(numlua.take(matrix, { 3, 1 }, 2),
    { { 3, 1 }, { 6, 4 } })
end)

test("take accepts a scalar index", function()
  assert_tensor(numlua.take(values, 2), { 20 })
end)

test("take preserves a 2-D table index shape", function()
  local matrix = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  assert_tensor(numlua.take(matrix, { { 1, 2 }, { 2, 1 } }),
    { { 1, 2 }, { 2, 1 } })
end)

test("take rejects fractional table indices", function()
  assert_error(function() numlua.take(values, { 1.5 }) end, "integers")
  assert_error(function() numlua.take(values, { true }) end, "numeric")
end)
