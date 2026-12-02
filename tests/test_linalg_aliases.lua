--
-- matvec/vecmat and matrix transpose aliases.
--

local numlua = require("numlua")

test("linalg.matmul mirrors top-level matrix multiplication", function()
  local a = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" })
  local b = numlua.array({ { 5, 6 }, { 7, 8 } }, { dtype = "float64" })
  assert_tensor(numlua.linalg.matmul(a, b), { { 19, 22 }, { 43, 50 } })
end)

test("linalg.matvec computes matrix-vector products", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "float64" })
  assert_tensor(numlua.linalg.matvec(matrix, numlua.array({ 1, 1, 1 },
    { dtype = "float64" })), { 6, 15 })
  assert_error(function() numlua.linalg.matvec(matrix,
    numlua.array({ 1, 2 })) end, "incompatible")
end)

test("linalg.vecmat computes vector-matrix products", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "float64" })
  assert_tensor(numlua.linalg.vecmat(numlua.array({ 1, 2 },
    { dtype = "float64" }), matrix), { 9, 12, 15 })
  assert_error(function() numlua.linalg.vecmat(numlua.array({ 1, 2 }),
    numlua.zeros(3, 2) ) end, "incompatible")
end)

test("matvec supports broadcast batches", function()
  local matrices = numlua.array({
    { { 1, 0 }, { 0, 1 } },
    { { 2, 0 }, { 0, 3 } },
  }, { dtype = "float64" })
  local vectors = numlua.array({ { 2, 4 }, { 2, 4 } },
    { dtype = "float64" })
  assert_tensor(numlua.linalg.matvec(matrices, vectors),
    { { 2, 4 }, { 4, 12 } })
end)

test("matrix_transpose swaps the last two axes", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  assert_tensor(numlua.matrix_transpose(matrix),
    { { 1, 4 }, { 2, 5 }, { 3, 6 } })
  local batched = numlua.array({
    { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } },
  }, { dtype = "int64" })
  assert_shape(numlua.matrix_transpose(batched), { 2, 2, 2 })
  assert_error(function() numlua.matrix_transpose(numlua.zeros(3)) end,
    "2-D")
end)

test("permute_dims follows transpose axes", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  assert_tensor(numlua.permute_dims(matrix, { 2, 1 }),
    { { 1, 4 }, { 2, 5 }, { 3, 6 } })
  assert_error(function()
    numlua.permute_dims(matrix, { 1, 1 })
  end, "unique")
end)
