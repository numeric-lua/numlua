--
-- axis-table norms, matrix_norm keepdims, tensorsolve axes, tensorinv negatives.
--

local numlua = require("numlua")

test("linalg.norm accepts an axis table", function()
  local values = numlua.ones(2, 2, 2)
  local result = numlua.linalg.norm(values, 2, { 1, 2 })
  assert_shape(result, { 2 })
  assert_tensor(result, { 2, 2 })
  assert_error(function() numlua.linalg.norm(values, 2, { 1, 1 }) end,
    "unique")
end)

test("vector_norm accepts an axis table", function()
  local values = numlua.ones(2, 2, 2)
  local result = numlua.linalg.vector_norm(values, 1, { 1, 2 })
  assert_tensor(result, { 4, 4 })
end)

test("matrix_norm supports keepdims", function()
  local values = numlua.zeros(2, 3, 4)
  assert_shape(numlua.linalg.matrix_norm(values), { 2 })
  assert_shape(numlua.linalg.matrix_norm(values, "fro", true), { 2, 1, 1 })
  assert_shape(numlua.linalg.matrix_norm(numlua.zeros(2, 3), "fro", true),
    { 1, 1 })
end)

test("tensorsolve supports axes permutations", function()
  local a = numlua.zeros(2, 2, 2, 2, { dtype = "float64" })
  a:set(1, 1, 1, 1, 1); a:set(1, 2, 1, 2, 1)
  a:set(2, 1, 2, 1, 1); a:set(2, 2, 2, 2, 1)
  local b = numlua.eye(2, { dtype = "float64" })
  local solution = numlua.linalg.tensorsolve(a, b, { 1, 2, 3, 4 })
  assert_tensor(solution, { { 1, 0 }, { 0, 1 } })
  assert_error(function() numlua.linalg.tensorsolve(a, b, { 1, 1, 3, 4 })
    end, "unique")
end)

test("tensorinv accepts negative ind", function()
  local identity = numlua.eye(4, { dtype = "float64" }):reshape(2, 2, 2, 2)
  local positive = numlua.linalg.tensorinv(identity, 2)
  local negative = numlua.linalg.tensorinv(identity, -2)
  assert_true(positive:equal(negative))
  assert_error(function() numlua.linalg.tensorinv(identity, 0) end,
    "1..ndim-1")
end)
