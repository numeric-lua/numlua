--
-- busdaycalendar, errstate, sort_complex, and einsum_path.
--

local numlua = require("numlua")

test("busdaycalendar stores masks and holidays", function()
  local cal = numlua.busdaycalendar("1111000", { "2020-01-01" })
  assert_eq(cal.weekmask, "1111000")
  assert_eq(cal.holidays[1], "2020-01-01")
  assert_eq(numlua.is_busday("2020-01-01", nil, nil, cal):item(), false)
  assert_eq(numlua.is_busday("2020-01-04", cal):item(), false)
  assert_eq(numlua.busday_count("2020-01-01", "2020-01-08",
    nil, nil, cal):item(), 3)
  assert_eq(numlua.busday_offset("2020-01-02", 1, "forward",
    nil, nil, cal), "2020-01-06")
  assert_error(function()
    numlua.is_busday("2020-01-01", "1111100", nil, cal)
  end, "cannot be combined")
  assert_error(function() numlua.busdaycalendar("bad") end, "7-character")
end)

test("errstate restores prior state after callback", function()
  local before = numlua.geterr()
  local value, second = numlua.errstate({ divide = "raise" }, function()
    assert_eq(numlua.geterr().divide, "raise")
    return 7, "ok"
  end)
  assert_eq(value, 7)
  assert_eq(second, "ok")
  assert_eq(numlua.geterr().divide, before.divide)
  assert_error(function()
    numlua.errstate({ divide = "raise" }, function() error("boom") end)
  end, "boom")
  assert_eq(numlua.geterr().divide, before.divide)
  assert_error(function() numlua.errstate({}, "bad") end, "function")
end)

test("sort_complex sorts real inputs to complex along last axis", function()
  local values = numlua.sort_complex({ 5, 3, 6, 2, 1 })
  assert_true(values:is_complex())
  assert_eq(values:dtype(), "complex128")
  assert_near(values:real():totable(), { 1, 2, 3, 5, 6 }, 0)
  assert_near(values:imag():totable(), { 0, 0, 0, 0, 0 }, 0)
  local matrix = numlua.sort_complex({ { 3, 1 }, { 4, 2 } })
  assert_shape(matrix, { 2, 2 })
  assert_near(matrix:real():totable(), { { 1, 3 }, { 2, 4 } }, 0)
end)

test("einsum_path reports one/two operand paths", function()
  local matrix = numlua.zeros(2, 3)
  local vector = numlua.zeros(3)
  local path, info = numlua.einsum_path("ij,j->i", matrix, vector)
  assert_eq(path[1][1], 1)
  assert_eq(path[1][2], 2)
  assert_true(type(info) == "string" and info:find("contract") ~= nil)
  local single, single_info = numlua.einsum_path("ij->ji", matrix,
    "greedy")
  assert_eq(#single, 0)
  assert_true(single_info:find("single operand") ~= nil)
  local multi_path, multi_info = numlua.einsum_path(
    "ij,jk,kl->il", matrix, matrix, matrix)
  assert_eq(#multi_path, 2)
  assert_eq(multi_path[1][1], 1)
  assert_true(multi_info:find("contract 3 operands", 1, true) ~= nil)
  assert_error(function()
    numlua.einsum_path("i->i", vector, "fast")
  end, "optimize")
end)
