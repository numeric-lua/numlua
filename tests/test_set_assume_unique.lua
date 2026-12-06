--
-- assume_unique for set helpers.
--

local numlua = require("numlua")

test("intersect1d assume_unique skips deduplication", function()
  local values = numlua.intersect1d(
    numlua.array({ 2, 1, 2 }, { dtype = "int64" }),
    numlua.array({ 2, 3 }, { dtype = "int64" }), true)
  assert_tensor(values, { 2, 2 })
end)

test("setdiff1d assume_unique preserves input order", function()
  local values = numlua.setdiff1d(
    numlua.array({ 3, 1, 3 }, { dtype = "int64" }),
    numlua.array({ 1 }, { dtype = "int64" }), true)
  assert_tensor(values, { 3, 3 })
end)

test("setxor1d assume_unique skips final unique", function()
  local values = numlua.setxor1d(
    numlua.array({ 2, 1 }, { dtype = "int64" }),
    numlua.array({ 1, 3 }, { dtype = "int64" }), true)
  assert_tensor(values, { 2, 3 })
end)

test("assume_unique defaults to sorted unique results", function()
  local values = numlua.intersect1d(
    numlua.array({ 2, 1, 2 }, { dtype = "int64" }),
    numlua.array({ 2, 3 }, { dtype = "int64" }))
  assert_tensor(values, { 2 })
end)

test("set helpers validate assume_unique", function()
  assert_error(function()
    numlua.intersect1d(numlua.zeros(1), numlua.zeros(1), 1)
  end, "assume_unique")
  assert_error(function()
    numlua.setdiff1d(numlua.zeros(1), numlua.zeros(1), "yes")
  end, "assume_unique")
end)
