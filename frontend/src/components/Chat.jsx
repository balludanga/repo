import React, { useState } from 'react'
import axios from 'axios'

export default function Chat(){
  const [q, setQ] = useState('')
  const [loading, setLoading] = useState(false)
  const [messages, setMessages] = useState([])

  const send = async () => {
    if(!q) return
    const userMsg = { role: 'user', text: q }
    setMessages(m => [...m, userMsg])
    setQ('')
    setLoading(true)
    try{
      const res = await axios.post('/api/chat', { query: q })
      const ans = res.data.answer || 'No answer (scaffold)'
      setMessages(m => [...m, { role: 'assistant', text: ans }])
    }catch(err){
      setMessages(m => [...m, { role: 'assistant', text: 'Error contacting backend' }])
      console.error(err)
    }finally{
      setLoading(false)
    }
  }

  return (
    <div>
      <div style={{marginBottom:12}}>
        {messages.map((m, i) => (
          <div key={i} style={{marginBottom:8}}><strong>{m.role}:</strong> {m.text}</div>
        ))}
      </div>

      <div style={{display:'flex', gap:8}}>
        <input value={q} onChange={e=>setQ(e.target.value)} style={{flex:1, padding:8}} placeholder="Ask about UPSC topics, PYQs, or newspapers" />
        <button onClick={send} disabled={loading} style={{padding:'8px 12px'}}>{loading? '…' : 'Send'}</button>
      </div>
    </div>
  )
}
