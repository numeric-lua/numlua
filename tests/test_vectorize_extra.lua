--
-- lexsort, fromfunction, frompyfunc, and extended vectorize.
--

local numlua = require("numlua")

test("lexsort orders by the last key first", function()
  local indices = numlua.lexsort({
    numlua.array({ 1, 1, 0 }, { dtype = "int64" }),
    numlua.array({ 0, 1, 0 }, { dtype = "int64" }),
  })
  assert_tensor(indices, { 3, 1, 2 })
  assert_dtype(indices, "int64")
end)

test("fromfunction receives 0-based coordinate tensors", function()
  local result = numlua.fromfunction(function(coordinates)
    return coordinates[1]:mul(10):add(coordinates[2])
  end, { 2, 3 })
  assert_shape(result, { 2, 3 })
  assert_tensor(result, { { 0, 1, 2 }, { 10, 11, 12 } })
  assert_error(function() numlua.fromfunction(function() return 0 end, {})
    end, "shape")
end)

test("frompyfunc wraps unary and multi-output functions", function()
  local double = numlua.frompyfunc(function(value) return value * 2 end, 1, 1)
  assert_tensor(double(numlua.array({ 1, 2, 3 },
    { dtype = "int64" })), { 2, 4, 6 })
  local pair = numlua.frompyfunc(function(a, b)
    return a + b, a * b
  end, 2, 2)
  local sum, product = pair(numlua.array({ 1, 2 },
    { dtype = "int64" }), numlua.array({ 3, 4 },
    { dtype = "int64" }))
  assert_tensor(sum, { 4, 6 })
  assert_tensor(product, { 3, 8 })
  assert_error(function() double(1, 2) end, "expects 1 arguments")
end)

test("vectorize supports excluded arguments", function()
  local wrapped = numlua.vectorize(function(value, offset)
    return value + offset
  end, nil, { 2 })
  assert_tensor(wrapped(numlua.array({ 1, 2, 3 },
    { dtype = "int64" }), 10), { 11, 12, 13 })
  assert_error(function() numlua.vectorize(function(x) return x end,
    nil, { 1 })(1) end, "at least one")
end)

test("vectorize supports multiple outputs", function()
  local wrapped = numlua.vectorize(function(value)
    return value, value * 2
  end, { "int64", "int64" })
  local single, doubled = wrapped(numlua.array({ 1, 2 },
    { dtype = "int64" }))
  assert_tensor(single, { 1, 2 })
  assert_tensor(doubled, { 2, 4 })
end)
