--
-- pad mode=empty.
--

local numlua = require("numlua")

test("pad empty allocates the padded shape", function()
  local values = numlua.zeros(2, 3)
  assert_shape(numlua.pad(values, 1, "empty"), { 4, 5 })
end)

test("pad empty preserves the original center", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  local padded = numlua.pad(values, { { 1, 1 }, { 2, 2 } }, "empty")
  assert_shape(padded, { 4, 6 })
  assert_eq(padded:get(2, 3), 1)
  assert_eq(padded:get(3, 4), 4)
end)

test("pad empty supports N-D tensors", function()
  local values = numlua.ones(2, 2, 2)
  local padded = numlua.pad(values, 1, "empty")
  assert_shape(padded, { 4, 4, 4 })
  assert_eq(padded:get(2, 2, 2), 1)
end)

test("pad empty keeps the dtype", function()
  local values = numlua.zeros(1, 2, { dtype = "int32" })
  assert_eq(numlua.pad(values, 1, "empty"):dtype(), "int32")
end)

test("pad empty rejects values", function()
  assert_error(function()
    numlua.pad(numlua.zeros(1), 1, "empty", 5)
  end, "does not accept")
end)
