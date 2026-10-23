import { NextResponse } from "next/server";

const FASTAPI_URL = "http://127.0.0.1:8000";

export async function POST(request: Request) {

    const task = await request.json();

    const response = await fetch(
        `${FASTAPI_URL}/schedule`,
        {
            method: "POST",
            headers: {
                "Content-Type":"application/json"
            },
            body: JSON.stringify(task)
        }
    );

    const result = await response.json();

    return NextResponse.json(result);

}