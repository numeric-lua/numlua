--
-- Boolean masks in delete.
--

local numlua = require("numlua")

test("delete accepts a boolean tensor mask", function()
  local values = numlua.array({ 10, 20, 30 }, { dtype = "int64" })
  local mask = numlua.array({ true, false, true }, { dtype = "bool" })
  assert_tensor(numlua.delete(values, mask), { 20 })
end)

test("delete accepts a boolean table mask with an axis", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  assert_tensor(numlua.delete(values, { false, true }, 1), { { 1, 2 } })
end)

test("delete validates mask length", function()
  assert_error(function()
    numlua.delete(numlua.zeros(3), { true, false })
  end, "mask has")
  assert_error(function()
    numlua.delete(numlua.zeros(3),
      numlua.array({ true }, { dtype = "bool" }))
  end, "mask has")
end)

test("delete numeric indices still work", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  assert_tensor(numlua.delete(values, { 1, 3 }), { 2 })
end)

test("delete mixed tables are rejected as indices", function()
  assert_error(function()
    numlua.delete(numlua.zeros(2), { true, 2 })
  end, "integers")
end)
