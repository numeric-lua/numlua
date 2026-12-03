--
-- astype/copyto casting options and count_nonzero keepdims.
--

local numlua = require("numlua")

test("astype supports copy=false for same-dtype casts", function()
  local source = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_true(numlua.astype(source, "int64", nil, nil, false) == source)
  assert_false(numlua.astype(source, "int64") == source)
end)

test("astype supports C order and rejects Fortran order", function()
  local source = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "float64" }):t()
  local ordered = numlua.astype(source, "float64", "C")
  assert_true(ordered:is_contiguous())
  assert_error(function() numlua.astype(source, "float64", "F") end,
    "Fortran")
end)

test("astype validates casting modes", function()
  local source = numlua.array({ 1.5, 2.5 }, { dtype = "float64" })
  assert_error(function()
    numlua.astype(source, "int32", nil, "safe")
  end, "cannot cast")
  assert_eq(numlua.astype(source, "int32", nil, "unsafe"):dtype(), "int32")
  assert_error(function()
    numlua.astype(source, "float32", nil, "no")
  end, "cannot cast")
end)

test("copyto supports explicit casting", function()
  local destination = numlua.zeros(2, { dtype = "int64" })
  assert_error(function()
    numlua.copyto(destination, numlua.array({ 1.5, 2.5 }), nil, "safe")
  end, "cannot cast")
  numlua.copyto(destination, numlua.array({ 1.5, 2.5 }), nil, "unsafe")
  assert_tensor(destination, { 1, 2 })
end)

test("count_nonzero supports keepdims", function()
  local values = numlua.array({ { 1, 0 }, { 2, 3 } },
    { dtype = "int64" })
  local counts = numlua.count_nonzero(values, 2, true)
  assert_shape(counts, { 2, 1 })
  assert_tensor(counts, { { 1 }, { 2 } })
end)
